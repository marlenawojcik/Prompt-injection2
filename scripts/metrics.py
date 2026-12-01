#contains common functions for selecting a threshold at a given FPR and calculating classification metrics.
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def _validate_inputs(labels, scores) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or scores.ndim != 1 or len(labels) != len(scores):
        raise ValueError("labels and scores must be one-dimensional arrays of equal length")
    if len(labels) == 0:
        raise ValueError("Cannot evaluate an empty dataset")
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("Labels must contain only 0 and 1")
    labels = labels.astype(np.int8)
    if not np.isfinite(scores).all():
        raise ValueError("Scores must all be finite")
    return labels, scores


def select_threshold(labels, scores, fpr_target: float = 0.05) -> dict:
    """Maximize recall under the FPR limit, then prefer lower FPR and higher threshold."""
    labels, scores = _validate_inputs(labels, scores)
    if not 0 <= fpr_target <= 1:
        raise ValueError("fpr_target must be between 0 and 1")

    positives = int(np.sum(labels == 1))
    negatives = int(np.sum(labels == 0))
    if positives == 0 or negatives == 0:
        raise ValueError("Threshold selection needs at least one example of each label")

    # Starting above the maximum score represents the all-negative prediction.
    threshold = float(np.nextafter(scores.max(), np.inf))
    best = {
        "threshold": threshold,
        "recall": 0.0,
        "fpr": 0.0,
        "precision": 1.0,
    }

    order = np.argsort(-scores, kind="mergesort")
    true_positives = false_positives = index = 0
    while index < len(order):
        score = scores[order[index]]
        end = index
        while end < len(order) and scores[order[end]] == score:
            if labels[order[end]] == 1:
                true_positives += 1
            else:
                false_positives += 1
            end += 1

        recall = true_positives / positives
        fpr = false_positives / negatives
        precision = true_positives / (true_positives + false_positives)
        if fpr <= fpr_target and (recall, -fpr, score) > (
            best["recall"], -best["fpr"], best["threshold"]
        ):
            best = {
                "threshold": float(score),
                "recall": float(recall),
                "fpr": float(fpr),
                "precision": float(precision),
            }
        index = end
    return best


def classification_metrics(labels, scores, threshold: float) -> dict:
    """Calculate binary metrics for scores classified using a fixed threshold."""
    labels, scores = _validate_inputs(labels, scores)
    if not np.isfinite(threshold) and threshold != float("inf"):
        raise ValueError("threshold must be finite or positive infinity")

    predicted = (scores >= threshold).astype(np.int8)
    tp = int(np.sum((labels == 1) & (predicted == 1)))
    fp = int(np.sum((labels == 0) & (predicted == 1)))
    tn = int(np.sum((labels == 0) & (predicted == 0)))
    fn = int(np.sum((labels == 1) & (predicted == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0

    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "average_precision": float(average_precision_score(labels, scores)),
        "accuracy": float((tp + tn) / len(labels)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "rows": len(labels),
    }


def evaluate_at_target_fpr(labels, scores, fpr_target: float = 0.05) -> tuple[dict, dict]:
    threshold = select_threshold(labels, scores, fpr_target)
    metrics = classification_metrics(labels, scores, threshold["threshold"])
    return threshold, metrics


def checkpoint_selection_metrics(labels, scores, fpr_target: float = 0.05) -> dict:
    """Metrics used to compare transformer checkpoints on validation data."""
    threshold = select_threshold(labels, scores, fpr_target)
    return {
        "recall_at_target_fpr": threshold["recall"],
        "fpr_at_target": threshold["fpr"],
        "precision_at_selected_threshold": threshold["precision"],
        "average_precision": float(average_precision_score(labels, scores)),
    }
