#implements classic TF-IDF-based models, including logistic regression and Linear SVM.
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from tqdm.auto import tqdm

from scripts.metrics import select_threshold
from scripts.models.performance import measure_prediction_performance


def make_vectorizer(settings: dict) -> TfidfVectorizer:
    options = settings.copy()
    options["ngram_range"] = tuple(options["ngram_range"])
    options["dtype"] = np.float32 if options.get("dtype") == "float32" else np.float64
    return TfidfVectorizer(**options)


def make_estimator(spec: dict, seed: int):
    options = spec.get("params", {}).copy()
    if options.get("class_weight") == "null":
        options["class_weight"] = None
    options["random_state"] = seed
    if spec["estimator"] == "LogisticRegression":
        return LogisticRegression(**options)
    if spec["estimator"] == "LinearSVC":
        return LinearSVC(**options)
    raise ValueError(f"Unsupported classical estimator: {spec['estimator']}")


def get_scores(model, features) -> tuple[np.ndarray, str]:
    if hasattr(model, "predict_proba"):
        positive_index = list(model.classes_).index(1)
        return model.predict_proba(features)[:, positive_index], "positive_class_probability"
    return model.decision_function(features), "decision_function"


def predict_in_batches(model, vectorizer, data, batch_size: int, progress_description: str):
    all_scores = np.empty(len(data), dtype=np.float32)
    offsets = range(0, len(data), batch_size)
    for offset in tqdm(offsets, desc=progress_description, unit="batch", leave=False):
        texts = data["text"].iloc[offset:offset + batch_size].tolist()
        features = vectorizer.transform(texts)
        scores, _ = get_scores(model, features)
        all_scores[offset:offset + len(scores)] = scores
    return all_scores


def train_classical_models(
    config: dict,
    train,
    validation,
    evaluation: dict,
    artifact_dir: Path,
    performance_samples: dict,
) -> tuple[dict, dict]:
    """Fit one shared TF-IDF vectorizer and the enabled classical classifiers."""
    import joblib

    enabled = [item for item in config["models"]["classical"] if item.get("enabled", False)]
    if not enabled:
        return {}, {"status": "skipped", "reason": "no classical models are enabled"}

    batch_size = int(config["prediction"]["evaluation_batch_size"])
    if batch_size < 1:
        raise ValueError("prediction.evaluation_batch_size must be at least 1")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    vectorizer = make_vectorizer(config["tfidf"])
    train_features = vectorizer.fit_transform(
        tqdm(train["text"], total=len(train), desc="TF-IDF vectorizer fit", unit="text")
    )
    vectorizer_path = artifact_dir / "tfidf_vectorizer.joblib"
    joblib.dump(vectorizer, vectorizer_path, compress=3)

    results = {}
    progress = tqdm(total=len(enabled), desc="Classical model fitting", unit="model")
    for spec in enabled:
        model_id = spec["id"]
        progress.set_postfix_str(f"fit {model_id}")
        try:
            model = make_estimator(spec, int(config["experiment"]["seed"]))
            model.fit(train_features, train["label"].to_numpy())
            model_path = artifact_dir / f"{model_id}.joblib"
            joblib.dump(model, model_path, compress=3)

            validation_scores = predict_in_batches(
                model, vectorizer, validation, batch_size, f"{model_id} validation"
            )
            threshold = select_threshold(
                validation["label"].to_numpy(),
                validation_scores,
                float(config["experiment"]["fpr_target"]),
            )["threshold"]

            def predict_one(text):
                features = vectorizer.transform([text])
                scores, _ = get_scores(model, features)
                return int(scores[0] >= threshold)

            performance = measure_prediction_performance(
                performance_samples,
                predict_one,
                "cpu",
                config["performance"],
            )

            score_type = (
                "positive_class_probability"
                if hasattr(model, "predict_proba") else "decision_function"
            )
            datasets = {
                "validation": {
                    "scores": validation_scores,
                    "score_type": score_type,
                }
            }
            for dataset_name, data in evaluation.items():
                scores = predict_in_batches(
                    model, vectorizer, data, batch_size, f"{model_id} test {dataset_name}"
                )
                datasets[dataset_name] = {
                    "scores": scores,
                    "score_type": score_type,
                }

            results[model_id] = {
                "status": "completed",
                "model_type": "classical",
                "estimator": spec["estimator"],
                "parameters": spec.get("params", {}),
                "training_rows": len(train),
                "artifact": str(model_path),
                "performance": performance,
                "datasets": datasets,
            }
        except Exception as error:
            results[model_id] = {
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
                "model_type": "classical",
            }
        finally:
            progress.update(1)
    progress.close()

    shared = {
        "status": "completed",
        "vectorizer_artifact": str(vectorizer_path),
        "feature_count": int(train_features.shape[1]),
    }
    return results, shared
