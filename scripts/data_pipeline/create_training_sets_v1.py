#creates smaller, balanced variants of the training set: 1/2, 1/5, 1/10, and 1/30 of the data.
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "data" / "prepared" / "train.csv"
OUTPUT_DIR = ROOT / "data" / "processedv1"
RANDOM_SEED = 42
REDUCTION_FACTORS = (30, 10, 5, 2)


def load_training_data() -> pd.DataFrame:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Training data not found: {INPUT_FILE}")

    data = pd.read_csv(INPUT_FILE, keep_default_na=False)
    if "label" not in data.columns or "id" not in data.columns:
        raise ValueError("Input dataset must contain 'id' and 'label' columns")
    if set(data["label"].dropna().unique()) != {0, 1}:
        raise ValueError("Input dataset must contain both labels 0 and 1")
    return data


def shuffled_rows_by_label(data: pd.DataFrame) -> dict[int, pd.DataFrame]:
    return {
        label: data.loc[data["label"] == label].sample(frac=1, random_state=RANDOM_SEED)
        for label in (0, 1)
    }


def create_variant(
    rows_by_label: dict[int, pd.DataFrame],
    source_size: int,
    factor: int,
) -> pd.DataFrame:
    # Use the same number from each class so the output is balanced.
    rows_per_label = (source_size // factor) // 2
    selected = pd.concat(
        [rows_by_label[label].head(rows_per_label) for label in (0, 1)],
        ignore_index=True,
    )
    return selected.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)


def main() -> None:
    data = load_training_data()
    rows_by_label = shuffled_rows_by_label(data)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for factor in REDUCTION_FACTORS:
        variant = create_variant(rows_by_label, len(data), factor)
        variant["original_id"] = variant["id"]
        variant = variant.drop(columns=["id"])
        output_file = OUTPUT_DIR / f"train_{factor}xsmaller.csv"
        temporary_file = output_file.with_suffix(output_file.suffix + ".tmp")
        variant.to_csv(temporary_file, index=False)
        temporary_file.replace(output_file)
        print(
            f"{output_file.relative_to(ROOT)}: {len(variant)} rows, "
            f"labels {variant['label'].value_counts().sort_index().to_dict()}"
        )


if __name__ == "__main__":
    main()
