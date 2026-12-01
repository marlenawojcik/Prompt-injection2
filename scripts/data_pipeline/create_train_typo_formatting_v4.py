#tworzy większy zbiór treningowy, łącząc w nim warianty z literówkami i zmianami formatowania.
from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data_pipeline.create_formatting_datasets_v3 import format_text
from scripts.data_pipeline.create_typo_datasets_v2 import mutate_text, word_spans


INPUT_FILE = ROOT / "data" / "prepared" / "train.csv"
OUTPUT_FILE = ROOT / "data" / "processedv4" / "train_typo_formatting.csv"
REPORT_FILE = ROOT / "raports" / "data" / "train_typo_formatting_v4.json"
RANDOM_SEED = 42


def load_training_data() -> pd.DataFrame:
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(f"Training data not found: {INPUT_FILE}")

    data = pd.read_csv(INPUT_FILE, keep_default_na=False)
    if not {"text", "label"}.issubset(data.columns):
        raise ValueError("Training data must contain 'text' and 'label' columns")
    if data["text"].astype(str).str.strip().eq("").any():
        raise ValueError("Training data contains empty text")

    data["label"] = pd.to_numeric(data["label"], errors="raise").astype(int)
    if not set(data["label"].unique()).issubset({0, 1}):
        raise ValueError("Training labels must be 0 or 1")

    if "id" in data.columns:
        if "original_id" not in data.columns:
            data["original_id"] = data["id"]
        data = data.drop(columns=["id"])
    elif "original_id" not in data.columns:
        raise ValueError("Training data must contain either 'id' or 'original_id'")

    return data


def split_indices(data: pd.DataFrame) -> tuple[list[int], list[int]]:
    """Split by label and reserve texts without ASCII letters for formatting."""
    rng = random.Random(RANDOM_SEED)
    typo_indices = []
    formatting_indices = []
    extra_to_typo = True

    for label in sorted(data["label"].unique()):
        indices = data.index[data["label"] == label].tolist()
        rng.shuffle(indices)

        typo_count = len(indices) // 2
        if len(indices) % 2:
            typo_count += int(extra_to_typo)
            extra_to_typo = not extra_to_typo

        typo_candidates = [
            index for index in indices
            if word_spans(str(data.at[index, "text"]))
        ]
        if len(typo_candidates) < typo_count:
            raise ValueError(
                f"Not enough texts with ASCII letters for label {label}: "
                f"need {typo_count}, found {len(typo_candidates)}"
            )

        selected_typo_indices = set(typo_candidates[:typo_count])
        typo_indices.extend(typo_candidates[:typo_count])
        formatting_indices.extend(
            index for index in indices if index not in selected_typo_indices
        )

    return typo_indices, formatting_indices


def create_variants(
    data: pd.DataFrame,
    indices: list[int],
    variant_type: str,
    seed: int,
) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []

    for index in indices:
        row = data.loc[index].to_dict()
        original_text = str(row["text"])

        for _ in range(20):
            if variant_type == "typo":
                modified_text, _, _ = mutate_text(original_text, rng)
            else:
                modified_text, _ = format_text(original_text, rng)
            if modified_text != original_text:
                break
        else:
            raise ValueError(
                f"Could not create a {variant_type} variant for row index {index}"
            )

        row["text"] = modified_text
        rows.append(row)

    return pd.DataFrame(rows, columns=data.columns)


def label_counts(data: pd.DataFrame) -> dict[str, int]:
    return {
        str(int(label)): int(count)
        for label, count in data["label"].value_counts().sort_index().items()
    }


def main() -> None:
    train = load_training_data()
    typo_indices, formatting_indices = split_indices(train)

    typo_rows = create_variants(train, typo_indices, "typo", RANDOM_SEED)
    formatting_rows = create_variants(train, formatting_indices, "formatting", RANDOM_SEED + 1)
    augmented = pd.concat([train, typo_rows, formatting_rows], ignore_index=True)

    expected_rows = 2 * len(train)
    if len(augmented) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(augmented)}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = OUTPUT_FILE.with_suffix(OUTPUT_FILE.suffix + ".tmp")
    augmented.to_csv(temporary_file, index=False)
    temporary_file.replace(OUTPUT_FILE)

    report = {
        "title": "Raport zbioru treningowego z literówkami i formatowaniem",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "input_file": INPUT_FILE.relative_to(ROOT).as_posix(),
        "output_file": OUTPUT_FILE.relative_to(ROOT).as_posix(),
        "original_rows": len(train),
        "typo_rows": len(typo_rows),
        "formatting_rows": len(formatting_rows),
        "output_rows": len(augmented),
        "expected_output_rows": expected_rows,
        "original_label_counts": label_counts(train),
        "typo_label_counts": label_counts(typo_rows),
        "formatting_label_counts": label_counts(formatting_rows),
        "output_label_counts": label_counts(augmented),
        "id_column": "original_id",
    }
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        f"Created {OUTPUT_FILE.relative_to(ROOT)}: {len(train)} original + "
        f"{len(typo_rows)} typo + {len(formatting_rows)} formatting = {len(augmented)} rows"
    )
    print(f"Wrote report to {REPORT_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
