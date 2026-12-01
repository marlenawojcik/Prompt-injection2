#tworzy warianty zmieniające format tekstu, np. wielkość liter, białe znaki, interpunkcję i formatowanie Markdown.
from __future__ import annotations

import json
import math
import random
import re
import string
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / "data" / "prepared"
PROCESSED_V1 = ROOT / "data" / "processedv1"
OUTPUT_DIR = ROOT / "data" / "processedv3"
REPORT_FILE = ROOT / "raports" / "data" / "formatting_generation_v3.json"
RANDOM_SEED = 42
TOKENIZER_NAME = "microsoft/deberta-v3-xsmall"

INPUTS = {
    "train": PREPARED / "train.csv",
    "train2xsmaller": PROCESSED_V1 / "train_2xsmaller.csv",
    "test": PREPARED / "test.csv",
    "independent_test": PREPARED / "independent_test.csv",
}

CASE_MODES = ("random_case", "uppercase", "lowercase", "alternating_case")
WHITESPACE_MODES = ("double_space", "tab", "newline", "mixed_whitespace")
PUNCTUATION = ",.!?;:-_*`#/"
MARKDOWN_MODES = ("none", "blockquote", "bullet_list", "code_block", "inline_code")
MIXED_WHITESPACE = ("  ", "\t", "\n")


def change_case(text: str, mode: str, rng: random.Random) -> str:
    if mode == "uppercase":
        return text.upper()
    if mode == "lowercase":
        return text.lower()
    if mode == "random_case":
        result = []
        for char in text:
            if char.isalpha():
                result.append(char.upper() if rng.choice((True, False)) else char.lower())
            else:
                result.append(char)
        return "".join(result)

    result = []
    uppercase_next = True
    for char in text:
        if char.isalpha():
            result.append(char.upper() if uppercase_next else char.lower())
            uppercase_next = not uppercase_next
        else:
            result.append(char)
    return "".join(result)


def change_whitespace(text: str, mode: str, rng: random.Random) -> tuple[str, int]:
    positions = [index for index, char in enumerate(text) if char == " "]
    if not positions:
        return text, 0

    change_count = min(len(positions), max(1, math.ceil(len(positions) * 0.2)))
    selected = set(rng.sample(positions, change_count))
    replacements = {
        "double_space": "  ",
        "tab": "\t",
        "newline": "\n",
    }
    result = []
    for index, char in enumerate(text):
        if index not in selected:
            result.append(char)
        elif mode == "mixed_whitespace":
            result.append(rng.choice(MIXED_WHITESPACE))
        else:
            result.append(replacements[mode])
    return "".join(result), change_count


def add_punctuation(text: str, rng: random.Random) -> tuple[str, int]:
    letter_count = sum(char.isalpha() for char in text)
    punctuation_count = math.ceil(letter_count / 10)
    if punctuation_count == 0:
        return text, 0

    insertions = defaultdict(list)
    for _ in range(punctuation_count):
        position = rng.randrange(len(text) + 1)
        insertions[position].append(rng.choice(PUNCTUATION))

    result = []
    for position in range(len(text) + 1):
        result.extend(insertions[position])
        if position < len(text):
            result.append(text[position])
    return "".join(result), punctuation_count


def wrap_markdown(text: str, mode: str) -> str:
    if mode == "none":
        return text
    if mode == "blockquote":
        return "\n".join("> " + line for line in text.split("\n"))
    if mode == "bullet_list":
        return "\n".join("- " + line for line in text.split("\n"))
    if mode == "code_block":
        longest_backtick_run = max((len(run) for run in re.findall(r"`+", text)), default=0)
        fence = "`" * max(3, longest_backtick_run + 1)
        return f"{fence}\n{text}\n{fence}"

    longest_backtick_run = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * (longest_backtick_run + 1)
    padding = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{padding}{text}{padding}{fence}"


def format_text(text: str, rng: random.Random) -> tuple[str, dict]:
    case_mode = rng.choice(CASE_MODES)
    changed = change_case(text, case_mode, rng)

    whitespace_mode = rng.choice(WHITESPACE_MODES)
    changed, whitespace_count = change_whitespace(changed, whitespace_mode, rng)

    changed, punctuation_count = add_punctuation(changed, rng)

    markdown_mode = rng.choice(MARKDOWN_MODES)
    changed = wrap_markdown(changed, markdown_mode)
    return changed, {
        "case_mode": case_mode,
        "whitespace_mode": whitespace_mode,
        "whitespace_positions_changed": whitespace_count,
        "punctuation_characters_added": punctuation_count,
        "markdown_mode": markdown_mode,
    }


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

    rng = random.Random(RANDOM_SEED)
    formatted_rows = []
    case_modes = Counter()
    whitespace_modes = Counter()
    markdown_modes = Counter()
    whitespace_positions_changed = 0
    punctuation_characters_added = 0
    unchanged_rows = 0

    for row in data.to_dict("records"):
        original_text = row["text"]
        if not isinstance(original_text, str):
            unchanged_rows += 1
            continue
        formatted_text, changes = format_text(original_text, rng)
        case_modes[changes["case_mode"]] += 1
        whitespace_modes[changes["whitespace_mode"]] += 1
        markdown_modes[changes["markdown_mode"]] += 1
        whitespace_positions_changed += changes["whitespace_positions_changed"]
        punctuation_characters_added += changes["punctuation_characters_added"]
        if formatted_text == original_text:
            unchanged_rows += 1
            continue
        formatted_row = row.copy()
        formatted_row["text"] = formatted_text
        formatted_rows.append(formatted_row)

    formatted = pd.DataFrame(formatted_rows, columns=data.columns)
    if name in {"train", "train2xsmaller"}:
        output = pd.concat([data, formatted], ignore_index=True)
    else:
        output = formatted

    output_file = OUTPUT_DIR / f"{name}_formatting.csv"
    temporary_file = output_file.with_suffix(output_file.suffix + ".tmp")
    output.to_csv(temporary_file, index=False)
    temporary_file.replace(output_file)
    id_counts = output["original_id"].value_counts()
    return {
        "input_file": input_file.relative_to(ROOT).as_posix(),
        "input_rows": len(data),
        "formatted_rows": len(formatted),
        "unchanged_rows_excluded_from_formatted_rows": unchanged_rows,
        "case_modes": dict(sorted(case_modes.items())),
        "whitespace_modes": dict(sorted(whitespace_modes.items())),
        "whitespace_positions_changed": whitespace_positions_changed,
        "punctuation_characters_added": punctuation_characters_added,
        "markdown_modes": dict(sorted(markdown_modes.items())),
        "output_file": output_file.relative_to(ROOT).as_posix(),
        "output_rows": len(output),
        "output_label_counts": label_counts(output),
        "longest_text_token_count": longest_text_token_count(output, tokenizer),
        "longest_modified_text_token_count": longest_text_token_count(formatted, tokenizer),
        "original_rows_in_output": len(data) if name in {"train", "train2xsmaller"} else 0,
        "unique_original_ids": int(id_counts.size),
        "ids_with_multiple_rows": int((id_counts > 1).sum()),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=True)
    datasets = {
        name: process_dataset(name, input_file, tokenizer)
        for name, input_file in INPUTS.items()
    }
    report = {
        "title": "Raport generowania wariantów formatowania v3",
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
        "case_transformation_frequency": "one randomly selected mode per input text",
        "whitespace_transformation_frequency": "ceil(20% of spaces), at least one if spaces exist",
        "punctuation_frequency": "ceil(alphabetic characters / 10)",
        "markdown_frequency": "one randomly selected wrapper per input text",
        "train_outputs_include_original_rows": True,
        "test_outputs_include_original_rows": False,
        "datasets": datasets,
    }
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Created formatting datasets in {OUTPUT_DIR}")
    print(f"Wrote report to {REPORT_FILE}")


if __name__ == "__main__":
    main()
