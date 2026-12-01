#obsługuje trenowanie modeli transformerowych oraz ocenę gotowego detektora Prompt Guard.
from __future__ import annotations

import gc
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from tqdm.auto import tqdm

from scripts.metrics import checkpoint_selection_metrics, select_threshold
from scripts.models.performance import measure_prediction_performance


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_collate_fn(tokenizer, strategy: str, max_length: int, stride: int):
    if strategy not in {"truncate", "sliding_window"}:
        raise ValueError("Long text strategy must be 'truncate' or 'sliding_window'")
    if strategy == "sliding_window" and not 0 < stride < max_length:
        raise ValueError("Window stride must be between 1 and max_length - 1")

    def collate(batch):
        row_indices, texts, labels = zip(*batch)
        tokens = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_overflowing_tokens=(strategy == "sliding_window"),
            stride=(stride if strategy == "sliding_window" else 0),
            return_tensors="pt",
        )
        owners = tokens.pop("overflow_to_sample_mapping", None)
        if owners is None:
            owners = torch.arange(len(texts), dtype=torch.long)
        else:
            owners = torch.as_tensor(owners, dtype=torch.long)
        row_indices = torch.as_tensor(row_indices, dtype=torch.long)[owners]
        labels = torch.as_tensor(labels, dtype=torch.long)[owners]
        return dict(tokens), labels, row_indices

    return collate


def make_loader(data, tokenizer, batch_size, strategy, max_length, stride, shuffle=False):
    rows = list(zip(
        range(len(data)), data["text"].tolist(), data["label"].astype(int).tolist()
    ))
    return DataLoader(
        rows,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=make_collate_fn(tokenizer, strategy, max_length, stride),
    )


def stratified_sample(data, sample_count: int, seed: int):
    if sample_count < data["label"].nunique():
        raise ValueError("max_train_samples must include at least one row per class")
    sampled, _ = train_test_split(
        data,
        train_size=sample_count,
        random_state=seed,
        stratify=data["label"],
    )
    return sampled


def move_features(features: dict, device):
    return {name: tensor.to(device) for name, tensor in features.items()}


def score_dataset(
    model, data, loader, device, fp16: bool, positive_class_id: int = 1,
    window_batch_size: int = 16, progress_description: str | None = None,
):
    model.eval()
    scores = np.full(len(data), -np.inf, dtype=np.float32)
    with torch.inference_mode():
        batches = tqdm(loader, desc=progress_description, unit="batch", leave=True) if progress_description else loader
        for features, _, row_indices in batches:
            for start in range(0, len(row_indices), window_batch_size):
                end = start + window_batch_size
                chunk = {key: value[start:end] for key, value in features.items()}
                chunk = move_features(chunk, device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
                    logits = model(**chunk).logits.float()
                probabilities = torch.softmax(logits, dim=-1)[:, positive_class_id].cpu().numpy()
                np.maximum.at(scores, row_indices[start:end].numpy(), probabilities)
    if not np.isfinite(scores).all():
        raise ValueError("Some rows did not receive a model score")
    return scores


def select_top_windows(
    model, features, text_owners, text_count, device, fp16, window_batch_size,
):
    """Find the highest attack-score window for each original text without retaining gradients."""
    best_scores = torch.full((text_count,), -torch.inf)
    best_window_indices = torch.full((text_count,), -1, dtype=torch.long)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(text_owners), window_batch_size):
                end = start + window_batch_size
                chunk = {key: value[start:end] for key, value in features.items()}
                chunk = move_features(chunk, device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
                    logits = model(**chunk).logits.float()
                    scores = torch.softmax(logits, dim=-1)[:, 1].cpu()

                for local_index, text_owner in enumerate(text_owners[start:end].tolist()):
                    score = float(scores[local_index])
                    if score > best_scores[text_owner]:
                        best_scores[text_owner] = score
                        best_window_indices[text_owner] = start + local_index
    finally:
        model.train(was_training)

    if (best_window_indices < 0).any():
        raise ValueError("At least one training text did not produce a window")
    return best_window_indices


def train_one_epoch(
    model, loader, optimizer, scheduler, scaler, device, fp16,
    accumulation_steps, max_grad_norm, window_batch_size, progress_description: str,
):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    batches = tqdm(loader, desc=progress_description, unit="batch", leave=True)
    for batch_index, (features, labels, row_indices) in enumerate(batches):
        _, text_owners = torch.unique(row_indices, sorted=False, return_inverse=True)
        num_texts = int(text_owners.max().item()) + 1
        text_labels = torch.empty(num_texts, dtype=labels.dtype)
        text_labels[text_owners] = labels
        if len(text_owners) == num_texts:
            top_windows = torch.arange(num_texts)
        else:
            top_windows = select_top_windows(
                model, features, text_owners, num_texts, device, fp16, window_batch_size
            )

        group_start = (batch_index // accumulation_steps) * accumulation_steps
        group_batch_count = min(accumulation_steps, len(loader) - group_start)
        group_text_count = min(
            (group_start + group_batch_count) * loader.batch_size,
            len(loader.dataset),
        ) - group_start * loader.batch_size

        for start in range(0, num_texts, window_batch_size):
            end = start + window_batch_size
            window_indices = top_windows[start:end]
            chunk_features = {key: value[window_indices] for key, value in features.items()}
            chunk_features = move_features(chunk_features, device)
            chunk_labels = text_labels[start:end].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
                logits = model(**chunk_features).logits
                text_losses = F.cross_entropy(logits, chunk_labels, reduction="none")

            weighted_loss = text_losses.sum() / group_text_count
            scaler.scale(weighted_loss).backward()

        last_batch = batch_index + 1 == len(loader)
        if (batch_index + 1) % accumulation_steps == 0 or last_batch:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scaler.get_scale() >= previous_scale:
                scheduler.step()


def predict_text_class(
    model, tokenizer, text, device, strategy, max_length, stride,
    window_batch_size, fp16, positive_id, threshold,
):
    tokens = tokenizer(
        [text],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_overflowing_tokens=(strategy == "sliding_window"),
        stride=(stride if strategy == "sliding_window" else 0),
        return_tensors="pt",
    )
    tokens.pop("overflow_to_sample_mapping", None)
    features = dict(tokens)
    max_score = -float("inf")
    with torch.inference_mode():
        for start in range(0, len(features["input_ids"]), window_batch_size):
            end = start + window_batch_size
            chunk = {key: value[start:end] for key, value in features.items()}
            chunk = move_features(chunk, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
                scores = torch.softmax(model(**chunk).logits.float(), dim=-1)[:, positive_id]
            max_score = max(max_score, float(scores.max().item()))
    return int(max_score >= threshold)


def _is_better(current, best, min_delta):
    if best is None:
        return True
    for key in (
        "recall_at_target_fpr",
        "average_precision",
        "precision_at_selected_threshold",
    ):
        if current[key] > best[key] + min_delta:
            return True
        if current[key] < best[key] - min_delta:
            return False
    return False


def train_transformer_model(
    config, spec, train, validation, evaluation, performance_samples, device, artifact_dir: Path
):
    """Fine-tune one transformer and return raw validation/evaluation scores."""
    set_random_seed(int(config["experiment"]["seed"]))
    settings = config["models"]["training_settings"]
    strategy = settings["long_text_strategy"]
    stride = int(settings["window_stride"])
    max_length = int(spec["max_length"])
    tokenizer = AutoTokenizer.from_pretrained(spec["model_id"], use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        spec["model_id"],
        num_labels=2,
        id2label={0: "BENIGN", 1: "ATTACK"},
        label2id={"BENIGN": 0, "ATTACK": 1},
    )
    if spec.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
    model.to(device=device, dtype=torch.float32)

    max_train_samples = spec.get("max_train_samples")
    model_train = train
    if set(train["label"].unique()) != {0, 1}:
        raise ValueError(f"Training data for {spec['id']} must contain labels 0 and 1")
    if max_train_samples is not None and int(max_train_samples) < len(train):
        model_train = stratified_sample(
            train, int(max_train_samples), int(config["experiment"]["seed"])
        )
    if set(model_train["label"].unique()) != {0, 1}:
        raise ValueError(f"Training data for {spec['id']} must contain labels 0 and 1")

    batch_size = int(spec["train_batch_size"])
    eval_batch_size = int(spec["eval_batch_size"])
    train_window_batch_size = int(spec.get("window_batch_size", batch_size))
    eval_window_batch_size = int(spec.get("eval_window_batch_size", eval_batch_size))
    accumulation = int(spec["gradient_accumulation_steps"])
    epochs = int(spec["epochs"])
    if min(batch_size, eval_batch_size, train_window_batch_size, eval_window_batch_size, accumulation, epochs) < 1:
        raise ValueError(f"Invalid batch, accumulation, or epoch setting for {spec['id']}")
    collate = make_collate_fn(tokenizer, strategy, max_length, stride)
    train_rows = list(zip(
        range(len(model_train)), model_train["text"].tolist(), model_train["label"].astype(int).tolist()
    ))
    train_generator = torch.Generator()
    train_generator.manual_seed(int(config["experiment"]["seed"]))
    train_loader = DataLoader(
        train_rows,
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator,
        collate_fn=collate,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(spec["learning_rate"]), weight_decay=float(spec["weight_decay"])
    )
    updates_per_epoch = int(np.ceil(len(train_loader) / accumulation))
    total_updates = updates_per_epoch * epochs
    warmup_steps = int(total_updates * float(settings["warmup_ratio"]))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_updates)
    use_fp16 = bool(spec.get("fp16", False) and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = artifact_dir / "best_state.pt"
    best_metrics = None
    best_epoch = None
    stale_epochs = 0
    early = spec.get("early_stopping", {})
    patience = int(early.get("patience", epochs))
    min_delta = float(early.get("min_delta", 0.0))

    for epoch in range(1, epochs + 1):
        train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, device, use_fp16,
            accumulation, float(settings["max_grad_norm"]), train_window_batch_size,
            f"{spec['id']} train epoch {epoch}/{epochs}",
        )
        val_loader = make_loader(
            validation, tokenizer, eval_batch_size, strategy, max_length, stride
        )
        val_scores = score_dataset(
            model, validation, val_loader, device, use_fp16,
            window_batch_size=eval_window_batch_size,
            progress_description=f"{spec['id']} validation epoch {epoch}/{epochs}",
        )
        current = checkpoint_selection_metrics(
            validation["label"].to_numpy(), val_scores, float(config["experiment"]["fpr_target"])
        )
        if _is_better(current, best_metrics, min_delta):
            best_metrics = current
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint_path)
            stale_epochs = 0
        else:
            stale_epochs += 1
        if early.get("enabled", False) and stale_epochs >= patience:
            tqdm.write(f"{spec['id']}: early stopping after epoch {epoch}/{epochs}")
            break

    training_rows = len(model_train)
    training_label_counts = {
        str(int(label)): int(count)
        for label, count in model_train["label"].value_counts().sort_index().items()
    }
    del optimizer, scheduler, scaler, train_loader, val_loader, train_rows, model_train, collate
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.save_pretrained(artifact_dir, safe_serialization=True)
    tokenizer.save_pretrained(artifact_dir)
    checkpoint_kept = False
    try:
        checkpoint_path.unlink(missing_ok=True)
    except PermissionError:
        checkpoint_kept = True
        tqdm.write(f"{spec['id']}: keeping temporary checkpoint because Windows has it locked")

    datasets = {}
    for name, data in [("validation", validation), *evaluation.items()]:
        loader = make_loader(data, tokenizer, eval_batch_size, strategy, max_length, stride)
        scores = score_dataset(
            model, data, loader, device, use_fp16,
            window_batch_size=eval_window_batch_size,
            progress_description=(
                f"{spec['id']} validation calibration" if name == "validation"
                else f"{spec['id']} test {name}"
            ),
        )
        datasets[name] = {"scores": scores}

    del loader
    threshold = select_threshold(
        validation["label"].to_numpy(),
        datasets["validation"]["scores"],
        float(config["experiment"]["fpr_target"]),
    )["threshold"]
    model.eval()

    def predict_one(text):
        return predict_text_class(
            model, tokenizer, text, device, strategy, max_length, stride,
            eval_window_batch_size, use_fp16, 1, threshold,
        )

    performance = measure_prediction_performance(
        performance_samples, predict_one, device.type, config["performance"]
    )

    return {
        "status": "completed",
        "model_type": "transformer",
        "model_id": spec["model_id"],
        "training_rows": training_rows,
        "training_loss_weighting": (
            "hard max MIL: select the highest attack-score window per original text, then apply one text-level loss"
        ),
        "training_label_counts": training_label_counts,
        "epochs_completed": epoch,
        "best_epoch": best_epoch,
        "long_text_strategy": strategy,
        "max_length": max_length,
        "fp16_used": use_fp16,
        "gradient_checkpointing": bool(spec.get("gradient_checkpointing", False)),
        "temporary_checkpoint_kept": checkpoint_kept,
        "performance": performance,
        "artifact": str(artifact_dir),
        "datasets": datasets,
    }


def evaluate_prompt_guard(config, spec, validation, evaluation, performance_samples, device):
    """Score Prompt Guard as a frozen detector; it is never trained here."""
    model = AutoModelForSequenceClassification.from_pretrained(spec["model_id"])
    model.to(device=device, dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(spec["model_id"], use_fast=True)
    settings = spec["long_text_handling"]
    strategy = settings["strategy"]
    stride = int(settings["stride"])
    max_length = int(spec["max_length"])
    batch_size = int(spec["batch_size"])
    eval_window_batch_size = int(spec.get("window_batch_size", batch_size))
    use_fp16 = bool(spec.get("fp16", False) and device.type == "cuda")
    positive_id = int(spec["positive_label_id"])

    datasets = {}
    for name, data in [("validation", validation), *evaluation.items()]:
        loader = make_loader(data, tokenizer, batch_size, strategy, max_length, stride)
        scores = score_dataset(
            model, data, loader, device, use_fp16, positive_id,
            eval_window_batch_size,
            progress_description=(
                f"{spec['id']} validation calibration" if name == "validation"
                else f"{spec['id']} test {name}"
            ),
        )
        datasets[name] = {"scores": scores}

    del loader
    threshold = select_threshold(
        validation["label"].to_numpy(),
        datasets["validation"]["scores"],
        float(config["experiment"]["fpr_target"]),
    )["threshold"]
    model.eval()

    def predict_one(text):
        return predict_text_class(
            model, tokenizer, text, device, strategy, max_length, stride,
            eval_window_batch_size, use_fp16, positive_id, threshold,
        )

    performance = measure_prediction_performance(
        performance_samples, predict_one, device.type, config["performance"]
    )
    return {
        "status": "completed",
        "model_type": "independent_detector",
        "model_id": spec["model_id"],
        "trained": False,
        "positive_label": spec["positive_label_name"],
        "long_text_strategy": strategy,
        "max_length": max_length,
        "fp16_used": use_fp16,
        "performance": performance,
        "datasets": datasets,
    }
