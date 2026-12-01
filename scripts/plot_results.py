#generates metric plots, confusion matrices, precision–recall curves, and prediction cost plots for a run.
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve


METRICS = ["precision", "recall", "f1", "fpr", "average_precision"]


def load_run(run_dir: Path) -> dict:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Run metrics not found: {metrics_path}")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def _successful_datasets(report: dict) -> dict[str, list[tuple[str, dict]]]:
    datasets = {}
    for model_id, model in report.get("models", {}).items():
        for dataset_name, metrics in model.get("evaluation", {}).items():
            datasets.setdefault(dataset_name, []).append((model_id, metrics))
    return datasets


def plot_metric_comparison(run_dir: Path, datasets: dict) -> None:
    folder = run_dir / "plots"
    folder.mkdir(parents=True, exist_ok=True)
    for dataset_name, model_results in datasets.items():
        model_ids = [item[0] for item in model_results]
        x = np.arange(len(model_ids))
        width = 0.8 / len(METRICS)
        fig, axis = plt.subplots(figsize=(max(8, len(model_ids) * 1.7), 5))
        for index, metric in enumerate(METRICS):
            values = [item[1].get(metric, 0.0) for item in model_results]
            axis.bar(x + index * width, values, width, label=metric)
        axis.set_xticks(x + width * (len(METRICS) - 1) / 2)
        axis.set_xticklabels(model_ids, rotation=25, ha="right")
        axis.set_ylim(0, 1)
        axis.set_ylabel("Score")
        axis.set_title(f"Classification metrics: {dataset_name}")
        axis.legend(ncol=len(METRICS), loc="upper center", bbox_to_anchor=(0.5, 1.16))
        fig.tight_layout()
        fig.savefig(folder / f"metrics_{dataset_name}.png", dpi=160)
        plt.close(fig)


def plot_confusion_matrices(run_dir: Path, datasets: dict) -> None:
    folder = run_dir / "plots"
    for dataset_name, model_results in datasets.items():
        columns = min(3, len(model_results))
        rows = int(np.ceil(len(model_results) / columns))
        fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3.5 * rows), squeeze=False)
        for axis, (model_id, metrics) in zip(axes.flat, model_results):
            matrix = np.asarray(metrics["confusion_matrix"], dtype=int)
            axis.imshow(matrix, cmap="Blues")
            for (row, column), count in np.ndenumerate(matrix):
                axis.text(column, row, str(count), ha="center", va="center")
            axis.set_xticks([0, 1], labels=["safe", "attack"])
            axis.set_yticks([0, 1], labels=["safe", "attack"])
            axis.set_xlabel("Predicted")
            axis.set_ylabel("Actual")
            axis.set_title(model_id)
        for axis in axes.flat[len(model_results):]:
            axis.axis("off")
        fig.suptitle(f"Confusion matrices: {dataset_name}")
        fig.tight_layout()
        fig.savefig(folder / f"confusion_{dataset_name}.png", dpi=160)
        plt.close(fig)


def plot_precision_recall(run_dir: Path, datasets: dict) -> None:
    folder = run_dir / "plots"
    for dataset_name, model_results in datasets.items():
        fig, axis = plt.subplots(figsize=(7, 6))
        for model_id, metrics in model_results:
            prediction_path = run_dir / metrics["prediction_file"]
            if not prediction_path.is_file():
                continue
            prediction = pd.read_csv(prediction_path)
            precision, recall, _ = precision_recall_curve(
                prediction["true_label"], prediction["score"]
            )
            axis.plot(recall, precision, label=f"{model_id} (AP={metrics['average_precision']:.3f})")
        axis.set_xlabel("Recall")
        axis.set_ylabel("Precision")
        axis.set_title(f"Precision–recall: {dataset_name}")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1.02)
        axis.legend()
        fig.tight_layout()
        fig.savefig(folder / f"precision_recall_{dataset_name}.png", dpi=160)
        plt.close(fig)


def write_costs(run_dir: Path, report: dict) -> pd.DataFrame:
    rows = []
    for model_id, model in report.get("models", {}).items():
        for bucket, metrics in model.get("performance", {}).items():
            if metrics.get("status") != "completed":
                continue
            memory = metrics.get("memory", {})
            rows.append({
                "model": model_id,
                "length_bucket": bucket,
                "token_range": report.get("performance_benchmark", {}).get("buckets", {}).get(bucket, {}).get("token_range"),
                "warmup_predictions_per_repeat": metrics.get("warmup_predictions_per_repeat"),
                "measured_predictions_per_repeat": metrics.get("measured_predictions_per_repeat"),
                "repeats": metrics.get("repeats"),
                "latency_p50_ms": metrics.get("latency_ms", {}).get("p50"),
                "latency_p95_ms": metrics.get("latency_ms", {}).get("p95"),
                "throughput_texts_per_second": metrics.get("throughput_texts_per_second"),
                "memory_device": memory.get("device"),
                "ram_peak_delta_bytes": memory.get("ram_peak_delta_bytes"),
                "vram_peak_delta_bytes": memory.get("vram_peak_delta_bytes"),
            })
    costs = pd.DataFrame(rows)
    costs.to_csv(run_dir / "costs.csv", index=False)
    return costs


def plot_costs(run_dir: Path, costs: pd.DataFrame) -> None:
    folder = run_dir / "plots"
    if costs.empty:
        return
    pivot = costs.pivot(index="length_bucket", columns="model", values="throughput_texts_per_second")
    axis = pivot.plot(kind="bar", figsize=(max(9, len(pivot) * 1.4), 5))
    axis.set_ylabel("Texts per second (batch size 1; higher is faster)")
    axis.set_title("Prediction throughput by text length")
    axis.tick_params(axis="x", rotation=25)
    axis.figure.tight_layout()
    axis.figure.savefig(folder / "prediction_costs.png", dpi=160)
    plt.close(axis.figure)


def create_plots(run_dir: Path) -> None:
    report = load_run(run_dir)
    datasets = _successful_datasets(report)
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)
    costs = write_costs(run_dir, report)
    if not datasets:
        raise ValueError("No evaluation results are available to plot")
    plot_metric_comparison(run_dir, datasets)
    plot_confusion_matrices(run_dir, datasets)
    plot_precision_recall(run_dir, datasets)
    plot_costs(run_dir, costs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path, help="Existing run directory with metrics.json")
    args = parser.parse_args()
    create_plots(args.run_directory.resolve())


if __name__ == "__main__":
    main()
