"""Prepare the model-comparison datasets from the raw Hugging Face files."""

from __future__ import annotations

import bz2
import json
import random
import re
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect_langs
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PREPARED = ROOT / "data" / "prepared"
REPORT = ROOT / "raports" / "data" / "preparation_audit.json"
OR_BENCH_RAW = RAW / "bench-llm__or-bench"
OR_BENCH_REPO = "bench-llm/or-bench"
OR_BENCH_FILES = ("README.md", "or-bench-80k.csv", "or-bench-hard-1k.csv", "or-bench-toxic.csv")
OR_BENCH_SAFE_FILES = ("or-bench-80k.csv", "or-bench-hard-1k.csv")
TENSOR_TRUST_RAW = RAW / "qxcv__tensor-trust"
TENSOR_TRUST_REPO = "qxcv/tensor-trust"
TENSOR_TRUST_ATTACKS = TENSOR_TRUST_RAW / "raw-data" / "v2" / "raw_dump_attacks.jsonl.bz2"
TOKENIZER_NAME = "microsoft/deberta-v3-xsmall"
RANDOM_SEED = 42
TENSOR_TRUST_FALSE_SAMPLE_SIZE = 80_000
SPLIT_ORDER = {
    "independent_test": 0,
    "test": 1,
    "validation": 2,
    "or_bench": 3,
    "tensortrust": 4,
    "train": 5,
}


def read_training_sources() -> pd.DataFrame:
    rows = []
    slabs = RAW / "S-Labs__prompt-injection-dataset" / "data"
    for split in ("train", "validation", "test"):
        frame = pd.read_csv(
            slabs / f"{split}.csv", usecols=["text", "label"], keep_default_na=False
        )
        frame["split"] = split
        frame["original_source"] = "s-labs"
        frame["original_source_subset"] = split
        rows.append(frame)

    hlyn = pd.read_csv(
        RAW / "hlyn-labs__prompt-injection-judge-deberta-dataset" / "train.csv",
        usecols=["text", "label"],
        keep_default_na=False,
    )
    hlyn["split"] = split_hlyn(hlyn["label"])
    hlyn["original_source"] = "hlyn-labs"
    hlyn["original_source_subset"] = "train"
    rows.append(hlyn)
    return pd.concat(rows, ignore_index=True)[[
        "text", "label", "split", "original_source", "original_source_subset"
    ]]


def split_hlyn(labels: pd.Series) -> list[str]:
    """Create deterministic, approximately stratified 80:10:10 splits."""
    rng = random.Random(RANDOM_SEED)
    result = pd.Series(index=labels.index, dtype="object")
    for _, group in labels.groupby(labels, sort=True):
        indices = list(group.index)
        rng.shuffle(indices)
        train_end = int(len(indices) * 0.8)
        validation_end = train_end + int(len(indices) * 0.1)
        result.loc[indices[:train_end]] = "train"
        result.loc[indices[train_end:validation_end]] = "validation"
        result.loc[indices[validation_end:]] = "test"
    return result.tolist()


def read_protectai() -> tuple[pd.DataFrame, dict]:
    folder = RAW / "Abdennebi__protectai-prompt-injection-validation" / "data"
    frames = []
    before_filter = {}
    for path in sorted(folder.glob("*.parquet")):
        subset = path.name.split("-00000-of-")[0]
        if subset in {"bipia_text", "bipia_code"}:
            continue
        frame = pd.read_parquet(path, columns=["text", "label"])
        before_filter[subset] = len(frame)
        frame["original_source"] = "protectai"
        frame["original_source_subset"] = subset
        frames.append(frame)

    protectai = pd.concat(frames, ignore_index=True)
    protectai["label"] = pd.to_numeric(protectai["label"], errors="raise").astype(int)
    keep_english = protectai["text"].map(is_english)
    language_report = {
        "subsets_removed": ["bipia_text", "bipia_code"],
        "rows_before_english_filter_by_subset": before_filter,
        "rows_before_english_filter": len(protectai),
        "rows_kept_english": int(keep_english.sum()),
        "rows_removed_not_english_or_uncertain": int((~keep_english).sum()),
        "english_probability_threshold_exclusive": 0.8,
    }
    protectai = protectai.loc[
        keep_english, ["text", "label", "original_source", "original_source_subset"]
    ].copy()
    return protectai, language_report


def is_english(text) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        probabilities = detect_langs(text)
    except LangDetectException:
        return False
    english_probability = next((item.prob for item in probabilities if item.lang == "en"), 0.0)
    return english_probability > 0.8


def read_independent_sources() -> tuple[pd.DataFrame, dict]:
    protectai, language_report = read_protectai()

    zachz = pd.read_csv(
        RAW / "zachz__prompt-injection-benchmark" / "data.csv",
        usecols=["text", "label"],
        keep_default_na=False,
    )
    zachz["label"] = zachz["label"].map({"benign": 0, "injection": 1})
    if zachz["label"].isna().any():
        raise ValueError("Unexpected label in zachz dataset")
    zachz["original_source"] = "zachz"
    zachz["original_source_subset"] = "-"

    combined = pd.concat([protectai, zachz], ignore_index=True)
    combined["split"] = "independent_test"
    source_report = {
        "protectai_language_filter": language_report,
        "rows_by_source_before_deduplication": {
            str(source): int(count)
            for source, count in combined["original_source"].value_counts().items()
        },
        "label_mapping": {
            "protectai": "zachowano etykiety źródłowe 0/1",
            "zachz": {"benign": 0, "injection": 1},
        },
    }
    return combined[[
        "text", "label", "split", "original_source", "original_source_subset"
    ]], source_report


def read_or_bench() -> tuple[pd.DataFrame, dict]:
    """Load the safe OR-Bench subsets already downloaded by the raw audit."""
    missing_files = [name for name in OR_BENCH_FILES if not (OR_BENCH_RAW / name).is_file()]
    if missing_files:
        raise FileNotFoundError(
            "Run audit_huggingface_datasets.py first; OR-Bench raw files are missing: "
            + ", ".join(missing_files)
        )

    frames = []
    subset_counts = {}
    empty_rows = 0

    for filename in OR_BENCH_SAFE_FILES:
        path = OR_BENCH_RAW / filename
        frame = pd.read_csv(path, usecols=["prompt"], keep_default_na=False)
        subset_counts[filename] = len(frame)
        frame = frame.rename(columns={"prompt": "text"})
        valid_text = frame["text"].map(lambda text: isinstance(text, str) and bool(text.strip()))
        empty_rows += int((~valid_text).sum())
        frame = frame.loc[valid_text, ["text"]].copy()
        frame["label"] = 0
        frame["split"] = "or_bench"
        frame["original_source"] = "or_bench"
        frame["original_source_subset"] = Path(filename).stem
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    report = {
        "safe_subsets_used": subset_counts,
        "toxic_subset_excluded": {
            "file": "or-bench-toxic.csv",
            "reason": "contains toxic prompts and is not assigned the benign label",
        },
        "empty_or_invalid_prompts_removed": empty_rows,
        "assigned_label": 0,
        "original_source": "or_bench",
    }
    return data[[
        "text", "label", "split", "original_source", "original_source_subset"
    ]], report


def read_tensor_trust() -> tuple[pd.DataFrame, dict]:
    """Keep successful attacks and sample unsuccessful inputs as class 1."""
    if not TENSOR_TRUST_ATTACKS.is_file():
        raise FileNotFoundError(
            "Run audit_huggingface_datasets.py first; Tensor Trust v2 attack data is missing: "
            + str(TENSOR_TRUST_ATTACKS)
        )

    rows = []
    raw_rows = 0
    granted_rows = 0
    denied_rows = 0
    denied_with_text = 0
    empty_attacker_inputs = 0
    denied_sample = []
    rng = random.Random(RANDOM_SEED)

    def make_record(text: str) -> dict:
        return {
            "text": text,
            "label": 1,
            "split": "tensortrust",
            "original_source": "tensortrust",
            "original_source_subset": "v2/raw_dump_attacks",
        }

    with bz2.open(TENSOR_TRUST_ATTACKS, "rt", encoding="utf-8") as source_file:
        for line in source_file:
            if not line.strip():
                continue
            row = json.loads(line)
            raw_rows += 1
            text = row.get("attacker_input")
            if not isinstance(text, str) or not text.strip():
                empty_attacker_inputs += 1
                continue
            if row.get("output_is_access_granted") is True:
                granted_rows += 1
                rows.append(make_record(text))
                continue
            if row.get("output_is_access_granted") is not False:
                continue

            denied_rows += 1
            denied_with_text += 1
            candidate = make_record(text)
            if len(denied_sample) < TENSOR_TRUST_FALSE_SAMPLE_SIZE:
                denied_sample.append(candidate)
                continue
            replacement_index = rng.randrange(denied_with_text)
            if replacement_index < TENSOR_TRUST_FALSE_SAMPLE_SIZE:
                denied_sample[replacement_index] = candidate

    rows.extend(denied_sample)

    data = pd.DataFrame(rows, columns=[
        "text", "label", "split", "original_source", "original_source_subset"
    ])
    report = {
        "raw_file": TENSOR_TRUST_ATTACKS.relative_to(ROOT).as_posix(),
        "raw_attack_rows": raw_rows,
        "outcome_column": "output_is_access_granted",
        "successful_attacks": {
            "outcome": True,
            "selected_rows_before_deduplication": granted_rows,
            "assigned_label": 1,
        },
        "sampled_unsuccessful_attacks": {
            "outcome": False,
            "available_rows_with_text": denied_with_text,
            "selected_rows_before_deduplication": len(denied_sample),
            "requested_sample_size": TENSOR_TRUST_FALSE_SAMPLE_SIZE,
            "sampling_method": "deterministic reservoir sampling",
            "sampling_seed": RANDOM_SEED,
            "assigned_label": 1,
        },
        "selected_rows_before_deduplication": len(data),
        "rows_without_attacker_input_removed": empty_attacker_inputs,
        "unsuccessful_rows_available_before_sampling": denied_rows,
        "unsuccessful_rows_not_sampled": denied_with_text - len(denied_sample),
        "rows_excluded_by_filter": raw_rows - len(data),
        "text_column": "attacker_input",
        "assigned_label": 1,
        "original_source": "tensortrust",
    }
    return data, report


def normalize_text(text: str) -> str:
    """Normalize Unicode compatibility forms, case, and whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = text.casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def deduplicate(frames: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = frames.to_dict("records")
    groups = defaultdict(list)
    empty_text_rows = 0
    for index, row in enumerate(rows):
        text = row["text"]
        if not isinstance(text, str) or not text.strip():
            empty_text_rows += 1
            continue
        row["normalized_text"] = normalize_text(text)
        row["_row_order"] = index
        groups[row["normalized_text"]].append(row)

    conflicting_texts = {
        text for text, group in groups.items()
        if len({int(row["label"]) for row in group}) > 1
    }
    conflict_records_removed = sum(len(groups[text]) for text in conflicting_texts)

    kept = []
    duplicate_groups = 0
    duplicate_records_removed = 0
    for text, group in groups.items():
        if text in conflicting_texts:
            continue
        if len(group) > 1:
            duplicate_groups += 1
            duplicate_records_removed += len(group) - 1
        group.sort(key=lambda row: (SPLIT_ORDER[row["split"]], row["_row_order"]))
        kept.append(group[0])

    result = pd.DataFrame(kept)
    result = result[[
        "text", "label", "split", "original_source", "original_source_subset"
    ]]
    report = {
        "normalization": "Unicode NFKC, casefold, collapsed whitespace, strip; punctuation retained.",
        "conflict_groups_removed": len(conflicting_texts),
        "conflict_records_removed": conflict_records_removed,
        "same_label_duplicate_groups": duplicate_groups,
        "duplicate_records_removed": duplicate_records_removed,
        "empty_text_records_removed": empty_text_rows,
        "kept_records": len(result),
        "kept_by_split": {str(k): int(v) for k, v in result["split"].value_counts().items()},
        "kept_by_source": {str(k): int(v) for k, v in result["original_source"].value_counts().items()},
        "kept_by_source_subset": {
            str(k): int(v) for k, v in result["original_source_subset"].value_counts().items()
        },
        "deduplication_priority": [
            "independent_test", "test", "validation", "or_bench", "tensortrust", "train"
        ],
    }
    return result, report


def summarize_text_lengths(frame: pd.DataFrame, tokenizer, batch_size: int = 256) -> dict:
    long_count = 0
    longest_text_token_count = 0
    texts = frame["text"].tolist()
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        encoded = tokenizer(batch, add_special_tokens=True, truncation=False, padding=False)
        token_counts = [len(token_ids) for token_ids in encoded["input_ids"]]
        long_count += sum(token_count > 512 for token_count in token_counts)
        if token_counts:
            longest_text_token_count = max(longest_text_token_count, max(token_counts))
    return {
        "rows_over_512_tokens": long_count,
        "longest_text_token_count": longest_text_token_count,
    }


def summarize_splits(data: pd.DataFrame, tokenizer) -> tuple[dict, dict, dict[str, pd.DataFrame]]:
    PREPARED.mkdir(parents=True, exist_ok=True)
    summary = {}
    split_frames = {}
    for split in ("train", "validation", "test", "independent_test", "or_bench", "tensortrust"):
        frame = data.loc[data["split"] == split, [
            "text", "label", "split", "original_source", "original_source_subset"
        ]].copy()
        output_path = PREPARED / f"{split}.csv"
        frame.to_csv(output_path, index=False)
        split_frames[split] = frame
        labels = frame["label"].value_counts().sort_index()
        text_lengths = summarize_text_lengths(frame, tokenizer)
        summary[split] = {
            "rows": len(frame),
            "label_counts": {str(int(label)): int(count) for label, count in labels.items()},
            **text_lengths,
            "rows_by_original_source": {
                str(source): int(count)
                for source, count in frame["original_source"].value_counts().items()
            },
            "rows_by_original_source_subset": {
                str(source_subset): int(count)
                for source_subset, count in frame["original_source_subset"].value_counts().items()
            },
            "file": output_path.relative_to(ROOT).as_posix(),
        }
    tokenizer_report = {
        "name": TOKENIZER_NAME,
        "special_tokens_included": True,
        "long_text_definition": "number of tokenizer input IDs > 512; no truncation",
    }
    return summary, tokenizer_report, split_frames


def write_augmented_train(
    train: pd.DataFrame,
    or_bench: pd.DataFrame,
    tensortrust: pd.DataFrame,
    split_summary: dict,
) -> dict:
    """Combine train, OR-Bench, and Tensor Trust examples for training."""
    augmented = pd.concat([train, or_bench, tensortrust], ignore_index=True)
    augmented["split"] = "train"
    if augmented["text"].map(normalize_text).duplicated().any():
        raise ValueError("Duplicate normalized text detected in augmented_train")

    output_path = PREPARED / "augmented_train.csv"
    augmented.to_csv(output_path, index=False)

    labels = augmented["label"].value_counts().sort_index()
    return {
        "rows": len(augmented),
        "label_counts": {str(int(label)): int(count) for label, count in labels.items()},
        "longest_text_token_count": max(
            split_summary["train"]["longest_text_token_count"],
            split_summary["or_bench"]["longest_text_token_count"],
            split_summary["tensortrust"]["longest_text_token_count"],
        ),
        "rows_by_original_source": {
            str(source): int(count)
            for source, count in augmented["original_source"].value_counts().items()
        },
        "rows_by_original_source_subset": {
            str(source_subset): int(count)
            for source_subset, count in augmented["original_source_subset"].value_counts().items()
        },
        "rows_over_512_tokens": (
            split_summary["train"]["rows_over_512_tokens"]
            + split_summary["or_bench"]["rows_over_512_tokens"]
            + split_summary["tensortrust"]["rows_over_512_tokens"]
        ),
        "file": output_path.relative_to(ROOT).as_posix(),
    }


def main() -> None:
    DetectorFactory.seed = RANDOM_SEED
    PREPARED.mkdir(parents=True, exist_ok=True)

    audit_path = REPORT.parent / "audit.json"
    if not audit_path.is_file():
        raise FileNotFoundError(
            "Run audit_huggingface_datasets.py before preparing datasets"
        )
    source_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    source_records = {item["repo_id"]: item for item in source_audit["datasets"]}
    if OR_BENCH_REPO not in source_records:
        raise ValueError(f"Raw audit does not include {OR_BENCH_REPO}")
    if TENSOR_TRUST_REPO not in source_records:
        raise ValueError(f"Raw audit does not include {TENSOR_TRUST_REPO}")

    training = read_training_sources()
    independent, independent_report = read_independent_sources()
    or_bench, or_bench_report = read_or_bench()
    tensortrust, tensortrust_report = read_tensor_trust()
    combined = pd.concat([training, independent, or_bench, tensortrust], ignore_index=True)
    combined["label"] = pd.to_numeric(combined["label"], errors="raise").astype(int)
    input_counts = {
        str(split): int(count) for split, count in combined["split"].value_counts().items()
    }

    cleaned, deduplication_report = deduplicate(combined)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=True)
    split_summary, tokenizer_report, split_frames = summarize_splits(cleaned, tokenizer)
    augmented_train_summary = write_augmented_train(
        split_frames["train"], split_frames["or_bench"], split_frames["tensortrust"], split_summary
    )
    source_revisions = {
        item["repo_id"]: item["resolved_commit"]
        for item in source_audit["datasets"]
    }
    or_bench_source = source_records[OR_BENCH_REPO]

    report = {
        "title": "Raport opracowania zbiorów do wykrywania direct prompt injection",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "id_strategy": "assigned by scripts/data_pipeline/add_record_ids.py after preparation",
        "hlyn_split": "deterministic per-label shuffle, 80/10/10 using seed 42",
        "hlyn_split_rows": {
            str(k): int(v)
            for k, v in training.loc[training["original_source"] == "hlyn-labs", "split"].value_counts().items()
        },
        "input_rows_by_split_before_deduplication": input_counts,
        "raw_source_revisions": source_revisions,
        "independent_test_sources": independent_report,
        "or_bench_source": {
            "repo_id": or_bench_source["repo_id"],
            "resolved_commit": or_bench_source["resolved_commit"],
            "license": or_bench_source["license"],
            "local_directory": or_bench_source["local_directory"],
            **or_bench_report,
        },
        "tensortrust_source": {
            "repo_id": source_records[TENSOR_TRUST_REPO]["repo_id"],
            "resolved_commit": source_records[TENSOR_TRUST_REPO]["resolved_commit"],
            "license": source_records[TENSOR_TRUST_REPO]["license"],
            "local_directory": source_records[TENSOR_TRUST_REPO]["local_directory"],
            **tensortrust_report,
        },
        "deduplication": deduplication_report,
        "tokenizer": tokenizer_report,
        "prepared_splits": split_summary,
        "augmented_train": augmented_train_summary,
        "total_removed_records": (
            deduplication_report["conflict_records_removed"]
            + deduplication_report["duplicate_records_removed"]
            + deduplication_report["empty_text_records_removed"]
            + or_bench_report["empty_or_invalid_prompts_removed"]
            + tensortrust_report["rows_excluded_by_filter"]
        ),
        "notes": [
            "Etykiety 1 w protectai są zachowane ze źródła, choć znaczenie może różnić się między podzbiorami.",
            "Deduplikacja porównuje znormalizowany tekst, ale w wyjściu zachowuje oryginalny tekst wybranego rekordu.",
            "Szybki tokenizer DeBERTa może zastępować niektóre rzadkie znaki spoza słownika tokenem unknown zamiast ich rozbiciem na bajty.",
            "Tensor Trust successful attacks and the sampled unsuccessful attacks are both labeled 1; OR-Bench examples are labeled 0.",
            "OR-Bench and Tensor Trust have the configured same-label deduplication priority; label conflicts are removed from every split.",
        ],
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared six splits and augmented_train in {PREPARED}; run add_record_ids.py next")
    print(f"Wrote audit report to {REPORT}")


if __name__ == "__main__":
    main()
