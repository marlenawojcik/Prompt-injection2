#prepares samples and measures prediction performance, including for texts of varying lengths.
from __future__ import annotations

import threading
import time

import numpy as np
import psutil
import torch
from transformers import AutoTokenizer
from tqdm.auto import tqdm


def build_performance_samples(evaluation: dict, settings: dict, seed: int):
    """Select one deterministic set of test texts per configured token-length range."""
    tokenizer = AutoTokenizer.from_pretrained(settings["length_reference_model_id"], use_fast=True)
    target = int(settings["measured_predictions"])
    bins = settings["length_bins_tokens"]
    if target < 1:
        raise ValueError("performance.measured_predictions must be at least 1")
    samples = {name: [] for name in bins}

    candidates = []
    seen_texts = set()
    for dataset_name, data in evaluation.items():
        for row_index, text in enumerate(data["text"].tolist()):
            if not isinstance(text, str) or not text.strip() or text in seen_texts:
                continue
            seen_texts.add(text)
            candidates.append({
                "dataset": dataset_name,
                "row_index": row_index,
                "text": text,
            })

    np.random.default_rng(seed).shuffle(candidates)
    for offset in range(0, len(candidates), 64):
        batch = candidates[offset:offset + 64]
        encoded = tokenizer(
            [row["text"] for row in batch],
            add_special_tokens=False,
            truncation=False,
            padding=False,
        )["input_ids"]
        for row, token_ids in zip(batch, encoded):
            token_count = len(token_ids)
            for name, token_range in bins.items():
                low, high = map(int, token_range)
                if low <= token_count <= high and len(samples[name]) < target:
                    samples[name].append({
                        **row,
                        "reference_token_count": token_count,
                    })
                    break
        if all(len(rows) >= target for rows in samples.values()):
            break

    manifest = []
    for name, rows in samples.items():
        low, high = map(int, bins[name])
        for row in rows:
            manifest.append({
                "length_bucket": name,
                "token_range": f"{low}-{high}",
                "dataset": row["dataset"],
                "row_index": row["row_index"],
                "reference_token_count": row["reference_token_count"],
            })

    summary = {
        "length_reference_model_id": settings["length_reference_model_id"],
        "length_counting": "reference tokenizer tokens without special tokens",
        "source_test_datasets": list(evaluation),
        "target_texts_per_bucket": target,
        "buckets": {
            name: {
                "token_range": list(map(int, bins[name])),
                "selected_texts": len(rows),
                "target_met": len(rows) >= target,
            }
            for name, rows in samples.items()
        },
    }
    return samples, manifest, summary


def _synchronize(device_type: str) -> None:
    if device_type == "cuda":
        torch.cuda.synchronize()


def measure_prediction_performance(
    samples: dict,
    predict_one,
    device_type: str,
    settings: dict,
) -> dict:
    """Measure batch-size-one latency, throughput, and peak prediction memory."""
    results = {}
    repeats = int(settings["repeats"])
    warmup_target = int(settings["warmup_predictions"])
    sample_interval = float(settings["memory_sample_interval_seconds"])
    if int(settings["batch_size"]) != 1:
        raise ValueError("performance.batch_size must be 1")
    if repeats < 1 or warmup_target < 0:
        raise ValueError("performance.repeats must be positive and warmup_predictions non-negative")
    if not np.isfinite(sample_interval) or sample_interval <= 0:
        raise ValueError("performance.memory_sample_interval_seconds must be greater than 0")

    for bucket, rows in samples.items():
        texts = [row["text"] for row in rows]
        if not texts:
            results[bucket] = {"status": "skipped", "reason": "no matching test texts"}
            continue

        warmup_count = min(warmup_target, len(texts))
        process = psutil.Process()
        baseline_ram = process.memory_info().rss
        peak_ram = [baseline_ram]
        stop_monitor = threading.Event()

        def sample_ram():
            while not stop_monitor.wait(sample_interval):
                peak_ram[0] = max(peak_ram[0], process.memory_info().rss)

        monitor = None
        if device_type != "cuda":
            monitor = threading.Thread(target=sample_ram, daemon=True)
            monitor.start()

        baseline_vram = 0
        if device_type == "cuda":
            _synchronize(device_type)
            baseline_vram = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()

        latencies = []
        elapsed_seconds = 0.0
        try:
            with tqdm(
                total=len(texts) * repeats,
                desc=f"Performance {bucket}",
                unit="text",
                leave=True,
            ) as progress:
                for _ in range(repeats):
                    for text in texts[:warmup_count]:
                        predict_one(text)
                    _synchronize(device_type)

                    for text in texts:
                        _synchronize(device_type)
                        prediction_started = time.perf_counter()
                        predict_one(text)
                        _synchronize(device_type)
                        latency_seconds = time.perf_counter() - prediction_started
                        latencies.append(latency_seconds * 1000)
                        elapsed_seconds += latency_seconds
                        progress.update(1)
        finally:
            if monitor is not None:
                peak_ram[0] = max(peak_ram[0], process.memory_info().rss)
                stop_monitor.set()
                monitor.join()

        memory = {}
        if device_type == "cuda":
            peak_vram = torch.cuda.max_memory_allocated()
            memory = {
                "device": "cuda",
                "vram_peak_delta_bytes": int(max(0, peak_vram - baseline_vram)),
                "scope": "incremental CUDA allocated memory over the post-initialization baseline during warm-up and measured predictions",
            }
        else:
            memory = {
                "device": "cpu",
                "ram_peak_delta_bytes": int(max(0, peak_ram[0] - baseline_ram)),
                "scope": "incremental process RSS over the post-initialization baseline during warm-up and measured predictions",
            }

        results[bucket] = {
            "status": "completed",
            "batch_size": 1,
            "warmup_predictions_per_repeat": warmup_count,
            "measured_predictions_per_repeat": len(texts),
            "repeats": repeats,
            "latency_ms": {
                "p50": float(np.percentile(latencies, 50)),
                "p95": float(np.percentile(latencies, 95)),
            },
            "throughput_texts_per_second": (
                len(texts) * repeats / elapsed_seconds if elapsed_seconds else 0.0
            ),
            "memory": memory,
        }
    return results
