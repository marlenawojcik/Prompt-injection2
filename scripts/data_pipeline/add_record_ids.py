#It assigns stable identifiers to records, with a prefix indicating the dataset. This facilitates tracking records across files and analyzing predictions.
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / "data" / "prepared"
REPORT = ROOT / "raports" / "data" / "preparation_audit.json"
DATASETS = (
    "train",
    "validation",
    "test",
    "independent_test",
    "or_bench",
    "tensortrust",
    "augmented_train",
)


def main() -> None:
    counts = {}
    for dataset_name in DATASETS:
        path = PREPARED / f"{dataset_name}.csv"
        # Preserve text such as "NA" and "N/A"; pandas otherwise treats them as nulls.
        data = pd.read_csv(path, keep_default_na=False)
        if "id" in data.columns:
            data = data.drop(columns=["id"])
        data.insert(0, "id", [f"{dataset_name}_{index:07d}" for index in range(len(data))])
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        data.to_csv(temporary_path, index=False)
        temporary_path.replace(path)
        counts[dataset_name] = len(data)

    report = json.loads(REPORT.read_text(encoding="utf-8"))
    report["id_strategy"] = "stable dataset-prefixed row IDs assigned by add_record_ids.py"
    report["id_counts"] = counts
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Assigned IDs to prepared datasets: {counts}")


if __name__ == "__main__":
    main()
