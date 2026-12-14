"""Shared evaluation and provenance helpers; importing this module never trains a model."""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

SPLITS = ("train", "val", "test")
PAIR_COLUMNS = ("text_a", "text_b", "label", "relation_type")


def write_json(path, value):
    """Replace a JSON file atomically, rejecting non-finite numbers."""
    path = Path(path)
    pending = path.with_name(path.name + ".tmp")
    pending.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    pending.replace(path)


def read_json(path):
    def invalid_constant(value):
        raise ValueError(f"Invalid JSON number: {value}")

    path = Path(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=invalid_constant)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc


def validated_scores(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=np.float64)
    if y.ndim != 1 or p.ndim != 1 or not len(y) or len(y) != len(p):
        raise ValueError("Labels and scores must be non-empty, equally sized 1-D arrays")
    if not np.isin(y, [0, 1]).all() or set(y.tolist()) != {0, 1}:
        raise ValueError("Evaluation requires both binary labels 0 and 1")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Scores must be finite numbers between 0 and 1")
    return y.astype(np.int64), p


def metrics(y, p, threshold):
    y, p = validated_scores(y, p)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be finite and between 0 and 1")
    prediction = (p >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, prediction, average="binary", zero_division=0
    )
    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "macro_f1": float(f1_score(y, prediction, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, prediction)),
        "auroc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "confusion_matrix": confusion_matrix(y, prediction, labels=[0, 1]).tolist(),
    }


def select_threshold(y, p):
    """Maximize validation positive-class F1; break ties at the first threshold."""
    y, p = validated_scores(y, p)
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], 1e-12
    )
    return float(thresholds[np.argmax(f1)])


def test_results(frame, scores, threshold):
    y, scores = validated_scores(frame.label.to_numpy(), scores)
    result = metrics(y, scores, threshold)
    result["at_0_5"] = metrics(y, scores, 0.5)
    predictions = frame.copy()
    predictions["score"] = scores
    predictions["prediction"] = (scores >= threshold).astype(int)
    predictions["correct"] = (predictions.prediction == y).astype(int)
    result["by_relation"] = {
        str(name): {
            "n": len(group),
            "predicted_duplicate_rate": float(group.prediction.mean()),
            "accuracy": float(group.correct.mean()),
        }
        for name, group in predictions.groupby("relation_type")
    }
    return result, predictions


def write_test_results(out, frame, scores, threshold):
    result, predictions = test_results(frame, scores, threshold)
    out = Path(out)
    for name, data in (
        ("test_predictions.csv", predictions),
        ("test_errors.csv", predictions[predictions.correct == 0]),
    ):
        pending = out / (name + ".tmp")
        data.to_csv(pending, index=False, encoding="utf-8-sig")
        pending.replace(out / name)
    # Metrics are the completion marker and are published after both CSV files.
    write_json(out / "test_metrics.json", result)
    return result


def read_pairs(path):
    path = Path(path)
    try:
        frame = pd.read_csv(
            path, keep_default_na=False,
            dtype={"text_a": str, "text_b": str, "relation_type": str},
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc
    missing = set(PAIR_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{path}: no pairs")
    for name in ("text_a", "text_b", "relation_type"):
        if frame[name].str.strip().eq("").any():
            raise ValueError(f"{path}: empty {name}")
    frame["label"] = pd.to_numeric(frame.label, errors="raise")
    if not frame.label.isin([0, 1]).all() or set(frame.label.unique()) != {0, 1}:
        raise ValueError(f"{path}: requires both binary labels 0 and 1")
    frame["label"] = frame.label.astype(np.int64)
    return frame


def read_splits(directory):
    data = {name: read_pairs(Path(directory) / f"{name}.csv") for name in SPLITS}
    texts = {name: set(df.text_a) | set(df.text_b) for name, df in data.items()}
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            if texts[left] & texts[right]:
                raise ValueError(f"Exact text leakage between {left} and {right}")
            if "split_group" in data[left] and "split_group" in data[right]:
                if set(data[left].split_group) & set(data[right].split_group):
                    raise ValueError(f"Group leakage between {left} and {right}")
    return data


def data_manifest(directory):
    files = {}
    for name in SPLITS:
        path = Path(directory) / f"{name}.csv"
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        files[path.name] = {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}
    return {"algorithm": "sha256", "directory": str(Path(directory).resolve()), "files": files}


def check_manifest(recorded, current):
    if not isinstance(recorded, dict) or recorded.get("algorithm") != "sha256":
        raise ValueError("Invalid data manifest")
    if recorded.get("files") != current["files"]:
        raise ValueError("Data SHA-256 mismatch: use the original splits or a new output directory")


def prepare_manifest(out, current, resumed=False):
    """Do not backfill a legacy checkpoint's unknown training data hashes."""
    path = Path(out) / "data_manifest.json"
    if path.exists():
        check_manifest(read_json(path), current)
    elif not resumed:
        write_json(path, current)


def runtime_environment(device):
    packages = {}
    for name in ("torch", "transformers", "numpy", "pandas", "scikit-learn", "scipy", "joblib"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    hardware = {"processor": platform.processor(), "logical_cpus": os.cpu_count()}
    if platform.system() == "Darwin":
        for key, field in (("machdep.cpu.brand_string", "processor"), ("hw.memsize", "memory_bytes")):
            try:
                result = subprocess.run(
                    ["sysctl", "-n", key], check=True, capture_output=True, text=True, timeout=5
                ).stdout.strip()
                hardware[field] = int(result) if field == "memory_bytes" else result
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "machine": platform.machine(), "device": str(device),
        "hardware": hardware, "packages": packages,
    }


@contextmanager
def record_run(out, device, resumed_from_epoch=0, **details):
    """Append an invocation record, including failed/interrupted wall-clock time."""
    path = Path(out) / "environment.json"
    previous = read_json(path) if path.exists() else None
    if previous is not None and (
        not isinstance(previous, dict) or previous.get("schema_version") != 1
        or not isinstance(previous.get("sessions"), list)
    ):
        raise ValueError(f"Invalid run record: {path}")
    record = previous or {
        "schema_version": 1, "sessions": [],
        "prior_runtime_unknown": bool(resumed_from_epoch),
    }
    for prior in record["sessions"]:
        if not isinstance(prior, dict):
            raise ValueError(f"Invalid session in {path}")
        if prior.get("status") == "running":
            # A killed process cannot flush its duration. Do not infer it from timestamps.
            prior.update(status="interrupted", seconds=None, duration_unknown=True)
            record["prior_runtime_unknown"] = True
    session = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "resumed_from_epoch": resumed_from_epoch, "status": "running",
        "environment": runtime_environment(device), **details,
    }
    record["sessions"].append(session)
    write_json(path, record)
    started = time.perf_counter()
    try:
        yield session
    except BaseException as exc:
        session["status"] = "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
        session["error_type"] = type(exc).__name__
        raise
    else:
        session["status"] = "completed"
    finally:
        session["seconds"] = time.perf_counter() - started
        session["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        record["recorded_seconds"] = sum(s.get("seconds") or 0 for s in record["sessions"])
        write_json(path, record)
