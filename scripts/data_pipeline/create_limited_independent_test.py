#creates a limited variant of an independent test set by excluding the spikee subset
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "data" / "prepared" / "independent_test.csv"
OUTPUT_FILE = ROOT / "data" / "prepared" / "limited_independent_test.csv"
SUBSET_COLUMN = "original_source_subset"
EXCLUDED_SUBSET = "spikee"
DATASET_NAME = "limited_independent_test"


def main() -> None:
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(f"Independent test dataset not found: {INPUT_FILE}")

    data = pd.read_csv(INPUT_FILE, keep_default_na=False)
    required_columns = {"id", "text", "label", "split", SUBSET_COLUMN}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(f"Input dataset is missing columns: {sorted(missing_columns)}")

    excluded = data[SUBSET_COLUMN].astype(str).str.casefold().eq(EXCLUDED_SUBSET)
    removed_rows = int(excluded.sum())
    if removed_rows == 0:
        raise ValueError(f"No records from subset '{EXCLUDED_SUBSET}' found in input")

    result = data.loc[~excluded].copy().reset_index(drop=True)
    result["id"] = [f"{DATASET_NAME}_{index:07d}" for index in range(len(result))]
    result["split"] = DATASET_NAME

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_FILE, index=False)

    print(
        f"Created {OUTPUT_FILE.relative_to(ROOT)}: {len(result)} rows; "
        f"removed {removed_rows} '{EXCLUDED_SUBSET}' rows; "
        f"labels {result['label'].value_counts().sort_index().to_dict()}"
    )


if __name__ == "__main__":
    main()
