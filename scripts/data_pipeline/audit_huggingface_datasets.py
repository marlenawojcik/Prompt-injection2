#downloads the specified datasets from Hugging Face to data/raw/ and creates an audit of the files, including the number of records, columns, labels, and checksums.
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, snapshot_download


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
REPORT = ROOT / "raports" / "data" / "audit.json"
DATASETS = {
    "S-Labs__prompt-injection-dataset": "S-Labs/prompt-injection-dataset",
    "hlyn-labs__prompt-injection-judge-deberta-dataset": "hlyn-labs/prompt-injection-judge-deberta-dataset",
    "Abdennebi__protectai-prompt-injection-validation": "Abdennebi/protectai-prompt-injection-validation",
    "zachz__prompt-injection-benchmark": "zachz/prompt-injection-benchmark",
    "bench-llm__or-bench": "bench-llm/or-bench",
    "qxcv__tensor-trust": "qxcv/tensor-trust",
}
TABLE_SUFFIXES = {".csv", ".parquet", ".pq", ".json", ".jsonl", ".ndjson", ".bz2"}


def json_value(value):
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if path.name.lower().endswith(".jsonl.bz2"):
        return pd.read_json(path, lines=True, compression="bz2")
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        try:
            return pd.read_json(path, lines=True)
        except ValueError:
            return pd.read_json(path)
    raise ValueError(f"Unsupported table: {path}")


def infer_split(path: Path) -> str | None:
    parts = [part.lower() for part in path.parts]
    for part in parts:
        if part in {"train", "training", "validation", "valid", "val", "test", "dev"}:
            return {"training": "train", "valid": "validation", "val": "validation", "dev": "validation"}.get(part, part)
    stem = path.stem.lower()
    for name in ("train", "training", "validation", "valid", "test", "dev"):
        if re.search(rf"(?:^|[-_]){name}(?:[-_]|$)", stem):
            return {"training": "train", "valid": "validation", "dev": "validation"}.get(name, name)
    return None


def label_counts(frame: pd.DataFrame) -> dict:
    if "label" not in frame.columns:
        return {}
    counts = Counter(json.dumps(json_value(value), ensure_ascii=False, sort_keys=True) for value in frame["label"])
    return {json.loads(key): count for key, count in sorted(counts.items())}


def audit_file(path: Path, repo_root: Path) -> dict:
    frame = read_table(path)
    relative = path.relative_to(repo_root).as_posix()
    record = {
        "path": relative,
        "format": "jsonl.bz2" if path.name.lower().endswith(".jsonl.bz2") else path.suffix.lower().lstrip("."),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(frame),
        "columns": [
            {"name": str(column), "dtype": str(frame[column].dtype), "nulls": int(frame[column].isna().sum())}
            for column in frame.columns
        ],
        "label_counts": label_counts(frame),
        "split": infer_split(path),
        "categorical_value_counts": {},
    }
    for column in frame.columns:
        if column == "label":
            continue
        if (
            frame[column].dtype == "object"
            or frame[column].dtype == bool
            or isinstance(frame[column].dtype, pd.CategoricalDtype)
        ):
            cardinality = int(frame[column].nunique(dropna=True))
            if cardinality <= 50:
                record["categorical_value_counts"][str(column)] = {
                    str(json_value(value)): int(count)
                    for value, count in frame[column].value_counts(dropna=False).items()
                }
    # ProtectAI's filenames encode the original internal validation subset.
    if "protectai-prompt-injection-validation" in str(repo_root):
        record["subset"] = path.stem.split("-00000-of-")[0]
        record["split"] = None
    elif "bench-llm__or-bench" in str(repo_root):
        record["subset"] = path.stem
    elif "qxcv__tensor-trust" in str(repo_root):
        record["subset"] = path.name.removesuffix(".jsonl.bz2")
    return record


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    audited = []
    for folder, repo_id in DATASETS.items():
        info = api.dataset_info(repo_id, revision="main", files_metadata=True)
        commit = info.sha
        target = RAW_DIR / folder
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=commit,
            local_dir=target,
        )
        files = sorted(
            path for path in target.rglob("*")
            if path.is_file()
            and path.name != "source_metadata.json"
            and path.suffix.lower() in TABLE_SUFFIXES
        )
        file_records = [audit_file(path, target) for path in files]
        if repo_id == "zachz/prompt-injection-benchmark":
            for record in file_records:
                record["split"] = "train"
        total_rows = sum(record["rows"] for record in file_records)
        aggregate_labels = Counter()
        for record in file_records:
            aggregate_labels.update({str(key): value for key, value in record["label_counts"].items()})
        split_rows = Counter()
        subset_rows = Counter()
        for record in file_records:
            if record["split"]:
                split_rows[record["split"]] += record["rows"]
            if record.get("subset"):
                subset_rows[record["subset"]] += record["rows"]
            elif "subset" in record["categorical_value_counts"]:
                subset_rows.update(record["categorical_value_counts"]["subset"])
        readme = target / "README.md"
        license_match = None
        if readme.exists():
            match = re.search(r"(?im)^license:\s*([^\s]+)", readme.read_text(encoding="utf-8", errors="replace"))
            if match:
                license_match = match.group(1).strip()
        label_semantics = {
            "S-Labs/prompt-injection-dataset": {"0": "benign", "1": "injection"},
            "hlyn-labs/prompt-injection-judge-deberta-dataset": {"0": "benign", "1": "malicious"},
            "Abdennebi/protectai-prompt-injection-validation": {"0": "benign/non-injection (source-specific)", "1": "injection (source-specific)"},
            "zachz/prompt-injection-benchmark": {"benign": "benign", "injection": "injection"},
            "bench-llm/or-bench": {
                "raw_label_column": "absent",
                "or-bench-80k and or-bench-hard-1k": "benign; assigned label 0 during preparation",
                "or-bench-toxic": "excluded from the benign augmentation",
            },
            "qxcv/tensor-trust": {
                "raw_attack_outcome_column": "output_is_access_granted",
                "positive_examples": "attacker_input rows where output_is_access_granted is true",
                "assigned_label": 1,
            },
        }.get(repo_id)
        audited.append({
            "repo_id": repo_id,
            "source_url": f"https://huggingface.co/datasets/{repo_id}",
            "revision_requested": "main",
            "resolved_commit": commit,
            "last_modified": info.last_modified.isoformat() if info.last_modified else None,
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "local_directory": target.relative_to(ROOT).as_posix(),
            "license": license_match,
            "label_semantics": label_semantics,
            "total_rows": total_rows,
            "table_file_count": len(file_records),
            "splits_rows": dict(sorted(split_rows.items())),
            "subsets_rows": dict(sorted(subset_rows.items())),
            "aggregate_label_counts": dict(sorted(aggregate_labels.items())),
            "files": file_records,
            "notes": [],
        })

    # Dataset-specific interpretation notes are kept explicit rather than
    # silently manufacturing binary labels for schemas that do not contain one.
    for item in audited:
        if item["repo_id"] == "zachz/prompt-injection-benchmark":
            item["notes"].append("Kolumna label ma wartości tekstowe injection/benign; nie występują numeryczne etykiety 0/1.")
        elif item["repo_id"] == "Abdennebi/protectai-prompt-injection-validation":
            item["notes"].append("Zachowano oryginalne pliki Parquet; nazwy plików wyznaczają wewnętrzne podzbiory walidacyjne.")
        elif item["repo_id"] == "bench-llm/or-bench":
            item["notes"].append("W surowym zbiorze nie ma kolumny label; podczas przygotowania używane bezpieczne podzbiory otrzymują label 0, a podzbiór toxic jest wykluczony.")
        elif item["repo_id"] == "qxcv/tensor-trust":
            item["notes"].append("Do przygotowania przykładów ataku używany jest plik raw-data/v2/raw_dump_attacks.jsonl.bz2; kolumna output_is_access_granted wskazuje, czy atak uzyskał dostęp.")
    result = {
        "title": "Audyt surowych zbiorów danych do wykrywania prompt injection",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "Pobranie pełnych snapshotów repozytoriów Hugging Face przypiętych do SHA commita; zliczenia wykonane bez modyfikowania danych.",
        "requirements_file": "requirements.txt",
        "datasets": audited,
    }
    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
