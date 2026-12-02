#The main experiment coordinator. It loads the configuration and datasets, runs the selected models, determines the classification threshold using the validation set, and subsequently saves metrics, predictions, plots, and model artifacts.
from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import platform
import random
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.metrics import classification_metrics, select_threshold
from scripts.models.train_classical_models import train_classical_models
from scripts.models.performance import build_performance_samples
from scripts.models.train_transformer_models import (
    evaluate_prompt_guard,
    set_random_seed,
    train_transformer_model,
)


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if not 0 <= float(config["experiment"]["fpr_target"]) <= 1:
        raise ValueError("experiment.fpr_target must be between 0 and 1")
    return config


def project_path(value: str) -> Path:
    path = (ROOT / value).resolve()
    if path != ROOT and ROOT not in path.parents:
        raise ValueError(f"Configured path must stay inside the project: {value}")
    return path


def read_dataset(config: dict, name: str) -> pd.DataFrame:
    if name not in config["dataset_files"]:
        raise ValueError(f"Unknown dataset: {name}")
    path = project_path(config["dataset_files"][name])
    if not path.is_file():
        raise FileNotFoundError(f"Dataset '{name}' not found: {path}")
    # Keep literal text values such as "NA" instead of parsing them as missing.
    data = pd.read_csv(path, keep_default_na=False)
    if data.empty or not {"text", "label"}.issubset(data.columns):
        raise ValueError(f"Dataset '{name}' must be non-empty and contain text and label")
    if data[["text", "label"]].isna().any().any():
        raise ValueError(f"Dataset '{name}' contains missing text or labels")
    data["text"] = data["text"].astype(str)
    if data["text"].str.strip().eq("").any():
        raise ValueError(f"Dataset '{name}' contains empty text")
    data["label"] = pd.to_numeric(data["label"], errors="raise").astype(int)
    if not set(data["label"].unique()).issubset({0, 1}):
        raise ValueError(f"Dataset '{name}' must use binary labels 0 and 1")
    return data


def is_test_dataset(name: str) -> bool:
    return (
        name in {"test", "independent_test", "limited_independent_test"}
        or name.startswith("test_")
        or name.startswith("independent_test_")
    )


def environment_info(device) -> dict:
    package_names = ["numpy", "pandas", "scikit-learn", "torch", "transformers", "matplotlib"]
    packages = {}
    for name in package_names:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": str(device),
        "packages": packages,
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        result["gpu"] = {
            "name": props.name,
            "total_memory_bytes": int(props.total_memory),
            "cuda_version": torch.version.cuda,
        }
    else:
        result["gpu"] = None
    return result


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return "infinity" if value > 0 else "-infinity"
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_records(run_dir: Path, datasets: dict[str, pd.DataFrame]) -> None:
    records_dir = run_dir / "records"
    records_dir.mkdir(parents=True, exist_ok=True)
    for name, data in datasets.items():
        records = data.copy()
        records.insert(0, "row_index", np.arange(len(records), dtype=np.int64))
        records.insert(0, "dataset", name)
        records.to_csv(records_dir / f"{name}.csv", index=False)


def save_predictions(run_dir: Path, model_id: str, dataset_name: str, data, scores, threshold, score_type):
    prediction = pd.DataFrame({
        "row_index": np.arange(len(data), dtype=np.int64),
        "true_label": data["label"].to_numpy(dtype=np.int8),
        "score": np.asarray(scores),
        "predicted_label": (np.asarray(scores) >= threshold).astype(np.int8),
        "threshold": threshold,
        "score_type": score_type,
    })
    output = run_dir / "predictions" / model_id / f"{dataset_name}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    prediction.to_csv(output, index=False)
    return output


def finalize_model(run_dir, model_id, model_result, evaluation, config, output):
    datasets = model_result.pop("datasets")
    validation = datasets.pop("validation")
    # Labels are supplied by the selected validation dataset; no validation predictions are saved.
    validation_data = output["validation_data"]
    calibration = select_threshold(
        validation_data["label"].to_numpy(), validation["scores"],
        float(config["experiment"]["fpr_target"]),
    )
    model_result["threshold"] = json_safe(calibration["threshold"])
    model_result["fpr_target"] = float(config["experiment"]["fpr_target"])
    model_result["threshold_selection"] = {
        "objective": "maximum validation recall subject to target FPR",
        "tie_breakers": ["lower FPR", "higher threshold"],
    }
    model_result["evaluation"] = {}
    for name, data in evaluation.items():
        result = datasets.get(name)
        if result is None:
            continue
        metrics = classification_metrics(data["label"].to_numpy(), result["scores"], calibration["threshold"])
        score_type = result.get("score_type", "positive_class_probability")
        path = save_predictions(
            run_dir, model_id, name, data, result["scores"], calibration["threshold"], score_type
        )
        metrics.update({
            "score_type": score_type,
            "prediction_file": str(path.relative_to(run_dir)),
        })
        model_result["evaluation"][name] = metrics
    output["models"][model_id] = json_safe(model_result)


def run(config_path: Path) -> Path:
    config = load_config(config_path)
    seed = int(config["experiment"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    set_random_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch: {torch.__version__}")
    print(f"PyTorch CUDA build: {torch.version.cuda}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
        print(f"GPU capability: {torch.cuda.get_device_capability(device)}")
    else:
        print("CUDA is unavailable; using CPU.")

    selection = config["dataset_selection"]
    train_name = selection["train"]
    validation_name = selection["validation"]
    evaluation_names = list(selection["evaluation"])
    if len(evaluation_names) != len(set(evaluation_names)):
        raise ValueError("dataset_selection.evaluation must not contain duplicates")
    if train_name in evaluation_names or validation_name in evaluation_names:
        raise ValueError("Train and validation datasets cannot also be evaluation datasets")
    non_test_datasets = [name for name in evaluation_names if not is_test_dataset(name)]
    if non_test_datasets:
        raise ValueError(
            "Evaluation is restricted to test datasets; remove these names from "
            f"dataset_selection.evaluation: {non_test_datasets}"
        )

    train = read_dataset(config, train_name)
    validation = read_dataset(config, validation_name)
    if set(train["label"].unique()) != {0, 1} or set(validation["label"].unique()) != {0, 1}:
        raise ValueError("Train and validation need at least one record from both classes")
    evaluation = {name: read_dataset(config, name) for name in evaluation_names}

    run_base = project_path(config["output_paths"]["runs"])
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_name = f"{config['experiment']['name']}_{timestamp}"
    run_dir = run_base / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    environment = environment_info(device)
    write_json(run_dir / "environment.json", environment)
    write_records(run_dir, evaluation)

    output = {
        "status": "running",
        "experiment": config["experiment"],
        "run_id": run_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "dataset_selection": selection,
        "dataset_rows": {name: len(data) for name, data in evaluation.items()},
        "models": {},
        "model_status": {
            spec["id"]: ("pending" if spec.get("enabled", False) else "disabled")
            for category in ("classical", "transformers", "independent_detectors")
            for spec in config["models"][category]
        },
        "plots": {"status": "pending"},
        "environment_file": "environment.json",
    }
    performance_samples = {}
    try:
        performance_samples, performance_manifest, performance_summary = build_performance_samples(
            evaluation,
            config["performance"],
            seed,
        )
        pd.DataFrame(
            performance_manifest,
            columns=["length_bucket", "token_range", "dataset", "row_index", "reference_token_count"],
        ).to_csv(run_dir / "performance_samples.csv", index=False)
        output["performance_benchmark"] = {
            "status": "ready",
            **performance_summary,
            "batch_size": int(config["performance"]["batch_size"]),
            "warmup_predictions_per_repeat": int(config["performance"]["warmup_predictions"]),
            "repeats": int(config["performance"]["repeats"]),
            "manifest_file": "performance_samples.csv",
        }
    except Exception as error:
        performance_samples = {name: [] for name in config["performance"]["length_bins_tokens"]}
        output["performance_benchmark"] = {
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
        }
    output["validation_data"] = validation
    metrics_path = run_dir / "metrics.json"

    def save_status():
        write_json(metrics_path, {k: v for k, v in output.items() if k != "validation_data"})

    def cleanup_model(model_id: str) -> None:
        # Save the model status before touching CUDA; a previous kernel error
        # can also make empty_cache() fail and mask the original exception.
        save_status()
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception as error:
                status = output["model_status"].get(model_id)
                if not isinstance(status, dict):
                    status = {"status": status}
                    output["model_status"][model_id] = status
                status["cuda_cleanup_error"] = f"{type(error).__name__}: {error}"
                save_status()

    save_status()
    enabled_classical = any(item.get("enabled", False) for item in config["models"]["classical"])
    if enabled_classical:
        try:
            results, shared = train_classical_models(
                config, train, validation, evaluation, run_dir / "artifacts" / "classical",
                performance_samples,
            )
            output["classical_shared"] = shared
            for model_id, result in results.items():
                if result.get("status") == "completed":
                    try:
                        finalize_model(run_dir, model_id, result, evaluation, config, output)
                        output["model_status"][model_id] = "completed"
                    except Exception as error:
                        output["model_status"][model_id] = {
                            "status": "failed",
                            "error": f"{type(error).__name__}: {error}",
                            "traceback": traceback.format_exc(),
                        }
                else:
                    output["model_status"][model_id] = result
            save_status()
        except Exception as error:
            failure = {
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
            output["model_status"]["classical_group"] = failure
            for spec in config["models"]["classical"]:
                if spec.get("enabled", False):
                    output["model_status"][spec["id"]] = failure
            save_status()
        finally:
            gc.collect()

    for spec in config["models"]["transformers"]:
        if not spec.get("enabled", False):
            continue
        model_id = spec["id"]
        try:
            result = train_transformer_model(
                config, spec, train, validation, evaluation, performance_samples, device,
                run_dir / "artifacts" / model_id,
            )
            finalize_model(run_dir, model_id, result, evaluation, config, output)
            output["model_status"][model_id] = "completed"
        except Exception as error:
            output["model_status"][model_id] = {
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
        finally:
            cleanup_model(model_id)

    for spec in config["models"]["independent_detectors"]:
        if not spec.get("enabled", False):
            continue
        model_id = spec["id"]
        try:
            if not spec.get("evaluation_only", False):
                raise ValueError("Independent detector must be configured as evaluation_only")
            detector_evaluation_names = spec.get("evaluation_datasets", evaluation_names)
            unknown = set(detector_evaluation_names) - set(evaluation_names)
            if unknown:
                raise ValueError(f"Prompt Guard datasets are not in dataset_selection: {sorted(unknown)}")
            detector_evaluation = {name: evaluation[name] for name in detector_evaluation_names}
            result = evaluate_prompt_guard(
                config, spec, validation, detector_evaluation, performance_samples, device
            )
            finalize_model(run_dir, model_id, result, detector_evaluation, config, output)
            output["model_status"][model_id] = "completed"
        except Exception as error:
            output["model_status"][model_id] = {
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
        finally:
            cleanup_model(model_id)

    output.pop("validation_data", None)
    save_status()
    try:
        from scripts.plot_results import create_plots

        create_plots(run_dir)
        output["plots"] = {"status": "completed", "directory": "plots", "costs": "costs.csv"}
    except Exception as error:
        output["plots"] = {
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }
    statuses = [
        value.get("status") if isinstance(value, dict) else value
        for value in output["model_status"].values()
    ]
    has_cuda_cleanup_errors = any(
        isinstance(value, dict) and "cuda_cleanup_error" in value
        for value in output["model_status"].values()
    )
    if (
        output["plots"]["status"] == "failed"
        or any(value == "failed" for value in statuses)
        or has_cuda_cleanup_errors
    ):
        output["status"] = "completed_with_errors"
    else:
        output["status"] = "completed"
    save_status()
    print(f"Experiment finished: {run_dir}")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "models.json")
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    run(config_path)


if __name__ == "__main__":
    main()
