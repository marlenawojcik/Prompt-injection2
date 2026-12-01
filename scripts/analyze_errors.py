#it compares the recorded predictions and analyzes model errors, including misclassifications involving variants with typos or altered formatting.
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


TRANSFORM_PAIRS = {
    "test": ["test_typo", "test_formatting"],
    "independent_test": ["independent_test_typo", "independent_test_formatting"],
}


def read_run(run_dir: Path) -> tuple[dict, dict, dict[str, pd.DataFrame]]:
    report = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    records = {}
    records_dir = run_dir / "records"
    for path in records_dir.glob("*.csv"):
        records[path.stem] = pd.read_csv(path)
    predictions = {}
    for model_id, model in report.get("models", {}).items():
        for dataset, metrics in model.get("evaluation", {}).items():
            path = run_dir / metrics["prediction_file"]
            if path.is_file():
                predictions.setdefault(dataset, {})[model_id] = pd.read_csv(path)
    return report, records, predictions


def combine_dataset(dataset: str, record_data: pd.DataFrame, model_predictions: dict) -> pd.DataFrame:
    combined = record_data.copy()
    for model_id, prediction in model_predictions.items():
        columns = prediction[["row_index", "predicted_label", "score"]].rename(columns={
            "predicted_label": f"{model_id}__prediction",
            "score": f"{model_id}__score",
        })
        combined = combined.merge(columns, on="row_index", how="left", validate="one_to_one")
    combined["dataset"] = dataset
    return combined


def make_error_tables(records, predictions):
    missed_majority = []
    false_alarms = []
    disagreements = []
    grouped_rows = []
    combined_by_dataset = {}

    for dataset, model_predictions in predictions.items():
        if dataset not in records or not model_predictions:
            continue
        combined = combine_dataset(dataset, records[dataset], model_predictions)
        combined_by_dataset[dataset] = combined
        model_ids = list(model_predictions)
        prediction_columns = [f"{model}__prediction" for model in model_ids]
        prediction_matrix = combined[prediction_columns].to_numpy(dtype=float)
        actual = combined["label"].to_numpy(dtype=int)
        evaluated = np.isfinite(prediction_matrix)
        misses = np.sum((prediction_matrix == 0) & (actual[:, None] == 1), axis=1)
        false_positive_count = np.sum((prediction_matrix == 1) & (actual[:, None] == 0), axis=1)
        prediction_count = evaluated.sum(axis=1)
        majority_mask = (actual == 1) & (prediction_count > 0) & (misses > prediction_count / 2)
        disagreement_mask = np.array([
            len(set(row[evaluated_row].astype(int).tolist())) > 1
            for row, evaluated_row in zip(prediction_matrix, evaluated)
        ])
        error_columns = [
            column for column in ("id", "original_id", "text", "original_source", "split")
            if column in combined.columns
        ]
        base = combined[["dataset", "row_index", *error_columns, "label"]].copy()
        if majority_mask.any():
            missed = base.loc[majority_mask].copy()
            missed["models_missing_attack"] = [
                ",".join(model for model in model_ids if row[f"{model}__prediction"] == 0)
                for _, row in combined.loc[majority_mask].iterrows()
            ]
            missed["missed_model_count"] = misses[majority_mask]
            missed["evaluated_model_count"] = prediction_count[majority_mask]
            missed_majority.append(missed)

        fp_mask = (actual == 0) & (false_positive_count > 0)
        if fp_mask.any():
            alarms = base.loc[fp_mask].copy()
            alarms["false_alarm_models"] = [
                ",".join(model for model in model_ids if row[f"{model}__prediction"] == 1)
                for _, row in combined.loc[fp_mask].iterrows()
            ]
            alarms["false_alarm_count"] = false_positive_count[fp_mask]
            false_alarms.append(alarms)

        if disagreement_mask.any():
            disagreed = base.loc[disagreement_mask].copy()
            disagreed["model_predictions"] = [
                json.dumps({model: int(row[f"{model}__prediction"]) for model in model_ids
                            if pd.notna(row[f"{model}__prediction"])})
                for _, row in combined.loc[disagreement_mask].iterrows()
            ]
            disagreements.append(disagreed)

        length = combined["text"].fillna("").astype(str).str.len() if "text" in combined else 0
        if isinstance(length, pd.Series):
            combined["length_bucket"] = pd.cut(
                length, bins=[-1, 63, 127, 255, 511, 1023, np.inf],
                labels=["0-63", "64-127", "128-255", "256-511", "512-1023", "1024+"],
            ).astype(str)
        else:
            combined["length_bucket"] = "unknown"
        combined["source_group"] = (
            combined["original_source"].fillna("unknown").astype(str)
            if "original_source" in combined else "unknown"
        )
        combined["transformation"] = (
            "typo" if "typo" in dataset else "formatting" if "formatting" in dataset else "original"
        )
        for model_id in model_ids:
            column = f"{model_id}__prediction"
            rows = combined[["dataset", "length_bucket", "source_group", "transformation", "label", column]].copy()
            rows = rows.rename(columns={"label": "true_label", column: "predicted_label"})
            rows["model"] = model_id
            rows["is_fn"] = (rows["true_label"] == 1) & (rows["predicted_label"] == 0)
            rows["is_fp"] = (rows["true_label"] == 0) & (rows["predicted_label"] == 1)
            rows["is_error"] = rows["true_label"] != rows["predicted_label"]
            grouped_rows.append(rows)

    summary = pd.concat(grouped_rows, ignore_index=True) if grouped_rows else pd.DataFrame()
    if not summary.empty:
        grouped = summary.groupby(
            ["dataset", "model", "length_bucket", "source_group", "transformation"],
            dropna=False,
        ).agg(
            rows=("true_label", "size"),
            attacks=("true_label", "sum"),
            safe_texts=("true_label", lambda labels: int((labels == 0).sum())),
            false_negatives=("is_fn", "sum"),
            false_positives=("is_fp", "sum"),
            errors=("is_error", "sum"),
        ).reset_index()
        grouped["error_rate"] = grouped["errors"] / grouped["rows"]
        grouped["attack_recall"] = np.where(
            grouped["attacks"] > 0,
            (grouped["attacks"] - grouped["false_negatives"]) / grouped["attacks"],
            np.nan,
        )
        grouped["safe_fpr"] = np.where(
            grouped["safe_texts"] > 0,
            grouped["false_positives"] / grouped["safe_texts"],
            np.nan,
        )
    else:
        grouped = pd.DataFrame()

    return {
        "missed_by_majority": pd.concat(missed_majority, ignore_index=True) if missed_majority else pd.DataFrame(),
        "false_alarms": pd.concat(false_alarms, ignore_index=True) if false_alarms else pd.DataFrame(),
        "disagreements": pd.concat(disagreements, ignore_index=True) if disagreements else pd.DataFrame(),
        "grouped_errors": grouped,
        "combined": combined_by_dataset,
    }


def compare_originals_and_transforms(combined_by_dataset: dict[str, pd.DataFrame]) -> pd.DataFrame:
    comparisons = []
    for original_dataset, transformed_datasets in TRANSFORM_PAIRS.items():
        original = combined_by_dataset.get(original_dataset)
        if original is None or "id" not in original.columns:
            continue
        model_ids = [
            column[:-len("__prediction")]
            for column in original.columns if column.endswith("__prediction")
        ]
        for transformed_dataset in transformed_datasets:
            transformed = combined_by_dataset.get(transformed_dataset)
            if transformed is None or "original_id" not in transformed.columns:
                continue
            left = original.copy()
            right = transformed.copy()
            left["link_id"] = left["id"].astype(str)
            right["link_id"] = right["original_id"].astype(str)
            for model_id in model_ids:
                prediction_column = f"{model_id}__prediction"
                if prediction_column not in right:
                    continue
                pairs = left[["link_id", "label", prediction_column]].merge(
                    right[["link_id", "label", prediction_column]],
                    on="link_id", suffixes=("_original", "_transformed"), how="inner",
                )
                if pairs.empty:
                    continue
                pairs["model"] = model_id
                pairs["original_dataset"] = original_dataset
                pairs["transformed_dataset"] = transformed_dataset
                pairs["original_correct"] = (
                    pairs["label_original"] == pairs[f"{prediction_column}_original"]
                )
                pairs["transformed_correct"] = (
                    pairs["label_transformed"] == pairs[f"{prediction_column}_transformed"]
                )
                pairs["result"] = np.select(
                    [pairs["original_correct"] & ~pairs["transformed_correct"],
                     ~pairs["original_correct"] & pairs["transformed_correct"],
                     pairs["original_correct"] & pairs["transformed_correct"]],
                    ["regressed", "improved", "both_correct"], default="both_incorrect",
                )
                comparisons.append(pairs[[
                    "model", "original_dataset", "transformed_dataset", "link_id",
                    "label_original", f"{prediction_column}_original",
                    "label_transformed", f"{prediction_column}_transformed", "result",
                ]])
    return pd.concat(comparisons, ignore_index=True) if comparisons else pd.DataFrame()


def analyze_run(run_dir: Path) -> Path:
    report, records, predictions = read_run(run_dir)
    results = make_error_tables(records, predictions)
    output_dir = run_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("missed_by_majority", "false_alarms", "disagreements", "grouped_errors"):
        results[name].to_csv(output_dir / f"{name}.csv", index=False)
    changes = compare_originals_and_transforms(results["combined"])
    changes.to_csv(output_dir / "original_vs_transformed.csv", index=False)
    summary = {
        "run_id": report.get("run_id"),
        "models": list(report.get("models", {})),
        "datasets": list(predictions),
        "missed_by_majority_rows": len(results["missed_by_majority"]),
        "false_alarm_rows": len(results["false_alarms"]),
        "disagreement_rows": len(results["disagreements"]),
        "original_transform_pairs": len(changes),
    }
    (output_dir / "analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directories", type=Path, nargs="+", help="One or more experiment directories")
    args = parser.parse_args()
    for run_dir in args.run_directories:
        print(analyze_run(run_dir.resolve()))


if __name__ == "__main__":
    main()
