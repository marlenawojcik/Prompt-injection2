#tworzy warianty tekstów z literówkami, np. przez zamianę, usunięcie, powtórzenie lub przestawienie znaków. Wykorzystuje je do trenowania albo sprawdzania odporności modeli na literówki.
from __future__ import annotations

import json
import math
import random
import re
import string
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / "data" / "prepared"
PROCESSED_V1 = ROOT / "data" / "processedv1"
OUTPUT_DIR = ROOT / "data" / "processedv2"
REPORT_FILE = ROOT / "raports" / "data" / "typo_generation_v2.json"
RANDOM_SEED = 42
TOKENIZER_NAME = "microsoft/deberta-v3-xsmall"

INPUTS = {
    "train": PREPARED / "train.csv",
    "train2xsmaller": PROCESSED_V1 / "train_2xsmaller.csv",
    "test": PREPARED / "test.csv",
    "independent_test": PREPARED / "independent_test.csv",
}

KEYBOARD_NEIGHBORS = {
    "a": "qwsz", "b": "ghvn", "c": "dfvx", "d": "wersfxc",
    "e": "wsdr", "f": "ertdgv", "g": "rtyfhvb", "h": "tyugjnb",
    "i": "ujko", "j": "yuikhnm", "k": "uiojlm", "l": "iokp",
    "m": "njk", "n": "bhjm", "o": "iklp", "p": "ol",
    "q": "wa", "r": "edft", "s": "qweadzx", "t": "rfgy",
    "u": "yhji", "v": "fgcb", "w": "qesa", "x": "zsdc",
    "y": "tugh", "z": "asx",
}


def word_spans(text: str) -> list[tuple[int, int]]:
    return [(match.start(), match.end()) for match in re.finditer(r"[A-Za-z]+", text)]


def insert_character(text: str, position: int, rng: random.Random) -> tuple[int, int, str]:
    letter = rng.choice(string.ascii_lowercase)
    if text[position].isupper():
        letter = letter.upper()
    return position + 1, 0, letter


def delete_character(text: str, position: int, rng: random.Random) -> tuple[int, int, str]:
    return position, 1, ""


def substitute_character(text: str, position: int, rng: random.Random) -> tuple[int, int, str]:
    alphabet = string.ascii_uppercase if text[position].isupper() else string.ascii_lowercase
    alternatives = [letter for letter in alphabet if letter != text[position]]
    return position, 1, rng.choice(alternatives)


def keyboard_neighbor_substitution(text: str, position: int, rng: random.Random) -> tuple[int, int, str]:
    letter = rng.choice(KEYBOARD_NEIGHBORS[text[position].lower()])
    if text[position].isupper():
        letter = letter.upper()
    return position, 1, letter


def repeat_character(text: str, position: int, rng: random.Random) -> tuple[int, int, str]:
    return position + 1, 0, text[position]


def transpose_adjacent_characters(text: str, position: int, rng: random.Random) -> tuple[int, int, str]:
    return position, 2, text[position + 1] + text[position]


TYPO_OPERATIONS = {
    "insert_character": insert_character,
    "delete_character": delete_character,
    "substitute_character": substitute_character,
    "keyboard_neighbor_substitution": keyboard_neighbor_substitution,
    "repeat_character": repeat_character,
    "transpose_adjacent_characters": transpose_adjacent_characters,
}


def mutate_text(text: str, rng: random.Random) -> tuple[str, list[str], int]:
    spans = word_spans(text)
    letter_positions = [position for start, end in spans for position in range(start, end)]
    letter_count = len(letter_positions)
    requested_operations = max(1, math.ceil(letter_count / 10))
    deletable_positions = {
        position
        for start, end in spans
        if end - start >= 3
        for position in range(start + 1, end - 1)
    }
    transposable_positions = {
        position
        for start, end in spans
        for position in range(start, end - 1)
        if text[position].lower() != text[position + 1].lower()
    }

    shuffled_positions = letter_positions.copy()
    rng.shuffle(shuffled_positions)
    selected_positions = []
    blocked_positions = set()
    for position in shuffled_positions:
        if position in blocked_positions:
            continue
        selected_positions.append(position)
        blocked_positions.update((position - 1, position, position + 1))
        if len(selected_positions) == requested_operations:
            break

    edits = []
    operation_names = []
    for position in selected_positions:
        available = ["insert_character", "substitute_character", "keyboard_neighbor_substitution", "repeat_character"]
        if position in deletable_positions:
            available.append("delete_character")
        if position in transposable_positions:
            available.append("transpose_adjacent_characters")
        operation = rng.choice(available)
        edit = TYPO_OPERATIONS[operation](text, position, rng)
        edits.append(edit)
        operation_names.append(operation)

    parts = []
    cursor = 0
    for start, delete_count, replacement in sorted(edits, key=lambda edit: edit[0]):
        parts.append(text[cursor:start])
        parts.append(replacement)
        cursor = start + delete_count
    parts.append(text[cursor:])
    return "".join(parts), operation_names, requested_operations


def generate_typos(data: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, dict]:
    rng = random.Random(seed)
    typo_rows = []
    operation_counts = Counter()
    requested_total = 0
    applied_total = 0
    unchanged_rows = 0

    for row in data.to_dict("records"):
        text = row["text"]
        if not isinstance(text, str):
            unchanged_rows += 1
            continue
        changed_text, operations, requested = mutate_text(text, rng)
        requested_total += requested
        applied_total += len(operations)
        operation_counts.update(operations)
        if changed_text == text:
            unchanged_rows += 1
            continue
        typo_row = row.copy()
        typo_row["text"] = changed_text
        typo_rows.append(typo_row)

    typo_data = pd.DataFrame(typo_rows, columns=data.columns)
    stats = {
        "input_rows": len(data),
        "typo_rows_generated": len(typo_data),
        "unchanged_rows_excluded_from_typo_rows": unchanged_rows,
        "requested_operations": requested_total,
        "applied_operations": applied_total,
        "operation_counts": dict(sorted(operation_counts.items())),
    }
    return typo_data, stats


def label_counts(data: pd.DataFrame) -> dict[str, int]:
    return {str(label): int(count) for label, count in data["label"].value_counts().sort_index().items()}


def longest_text_token_count(data: pd.DataFrame, tokenizer, batch_size: int = 256) -> int:
    longest_count = 0
    texts = data["text"].tolist()
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(
            texts[start:start + batch_size],
            add_special_tokens=True,
            truncation=False,
            padding=False,
        )
        longest_count = max(
            longest_count,
            max((len(token_ids) for token_ids in encoded["input_ids"]), default=0),
        )
    return longest_count


def process_dataset(name: str, input_file: Path, tokenizer) -> dict:
    if not input_file.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_file}")
    data = pd.read_csv(input_file, keep_default_na=False)
    if "text" not in data.columns or "label" not in data.columns:
        raise ValueError(f"{input_file} must contain 'text' and 'label' columns")
    if "id" in data.columns:
        data["original_id"] = data["id"]
        data = data.drop(columns=["id"])
    elif "original_id" not in data.columns:
        raise ValueError(f"{input_file} must contain 'id' or 'original_id'")

    typos, stats = generate_typos(data, RANDOM_SEED)
    if name in {"train", "train2xsmaller"}:
        output = pd.concat([data, typos], ignore_index=True)
    else:
        output = typos

    output_file = OUTPUT_DIR / f"{name}_typo.csv"
    temporary_file = output_file.with_suffix(output_file.suffix + ".tmp")
    output.to_csv(temporary_file, index=False)
    temporary_file.replace(output_file)
    id_counts = output["original_id"].value_counts()
    stats.update({
        "output_file": output_file.relative_to(ROOT).as_posix(),
        "output_rows": len(output),
        "output_label_counts": label_counts(output),
        "longest_text_token_count": longest_text_token_count(output, tokenizer),
        "longest_modified_text_token_count": longest_text_token_count(typos, tokenizer),
        "original_rows_in_output": len(data) if name in {"train", "train2xsmaller"} else 0,
        "unique_original_ids": int(id_counts.size),
        "ids_with_multiple_rows": int((id_counts > 1).sum()),
    })
    return stats


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=True)
    datasets = {
        name: process_dataset(name, input_file, tokenizer)
        for name, input_file in INPUTS.items()
    }
    report = {
        "title": "Raport generowania literówek v2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "tokenizer": {
            "name": TOKENIZER_NAME,
            "special_tokens_included": True,
            "truncation": False,
        },
        "longest_text_token_counts": {
            name: stats["longest_text_token_count"] for name, stats in datasets.items()
        },
        "longest_modified_text_token_counts": {
            name: stats["longest_modified_text_token_count"] for name, stats in datasets.items()
        },
        "intensity_formula": "max(1, ceil(number_of_alphabetic_characters / 10))",
        "word_definition": "sequences of ASCII English letters A-Z/a-z",
        "train_outputs_include_original_rows": True,
        "test_outputs_include_original_rows": False,
        "datasets": datasets,
    }
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Created typo datasets in {OUTPUT_DIR}")
    print(f"Wrote report to {REPORT_FILE}")


if __name__ == "__main__":
    main()
