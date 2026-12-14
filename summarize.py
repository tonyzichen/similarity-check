"""Verify saved experiments and render comparisons without loading or fitting models."""

import argparse
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from experiment_utils import (
    check_manifest, data_manifest, read_json, read_pairs, test_results, write_json,
)

METRIC_NAMES = ("precision", "recall", "f1", "macro_f1", "accuracy", "auroc", "average_precision")
PLOT_NAMES = ("training_curves.png", "confusion_matrices.png", "pr_curves.png", "relation_accuracy.png")
RELATION_NAMES = {
    "语义相同": "Same meaning", "同模板变式": "Template variant",
    "同知识点不同考查": "Same concept, different task", "关联知识点": "Related concepts",
    "同学科不同知识点": "Different concepts, same subject",
}


def assert_matches(actual, expected, location):
    """Check the full saved metric tree, including counts and per-relation results."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise ValueError(f"{location}: expected an object")
        for key, value in expected.items():
            if key not in actual:
                raise ValueError(f"{location}: missing {key}")
            assert_matches(actual[key], value, f"{location}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"{location}: wrong array size")
        for i, (left, right) in enumerate(zip(actual, expected)):
            assert_matches(left, right, f"{location}[{i}]")
    elif isinstance(expected, (int, float)):
        if (isinstance(actual, bool) or not isinstance(actual, (int, float))
                or not math.isfinite(actual)
                or (isinstance(expected, int) and actual != expected)
                or not math.isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-9)):
            raise ValueError(f"{location}: saved {actual!r}, recalculated {expected!r}")
    elif actual != expected:
        raise ValueError(f"{location}: inconsistent value")


def validate_history(path, threshold):
    if not path.exists():
        return None
    history = read_json(path)
    if not isinstance(history, list) or not history:
        raise ValueError(f"{path}: history must be a non-empty array")
    last_epoch = 0
    for row in history:
        if not isinstance(row, dict) or not isinstance(row.get("epoch"), int) or row["epoch"] <= last_epoch:
            raise ValueError(f"{path}: invalid epoch order")
        last_epoch = row["epoch"]
        for key in ("train_loss", "f1", "accuracy", "threshold"):
            value = row.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{path}: invalid {key}")
            if key != "train_loss" and value > 1:
                raise ValueError(f"{path}: invalid {key}")
        for key in ("train_seconds", "validation_seconds", "epoch_seconds"):
            if key in row and (not isinstance(row[key], (int, float))
                               or not math.isfinite(row[key]) or row[key] < 0):
                raise ValueError(f"{path}: invalid {key}")
    best = max(history, key=lambda row: row["f1"])
    assert_matches(threshold, {"epoch": best["epoch"], "threshold": best["threshold"],
                               "val_f1": best["f1"]}, str(path.parent / "best_threshold.json"))
    return history


def validate_environment(path):
    if not path.exists():
        return None
    record = read_json(path)
    if (not isinstance(record, dict) or record.get("schema_version") != 1
            or not isinstance(record.get("sessions"), list) or not record["sessions"]):
        raise ValueError(f"{path}: invalid environment record")
    for session in record["sessions"]:
        if (not isinstance(session, dict) or not isinstance(session.get("environment"), dict)
                or session.get("status") not in {"completed", "failed", "interrupted", "running"}):
            raise ValueError(f"{path}: invalid session")
        if session["status"] == "running":
            raise ValueError(f"{path}: experiment is still running or was not cleanly stopped")
        seconds = session.get("seconds")
        if session["status"] == "interrupted" and seconds is None and session.get("duration_unknown") is True:
            continue
        if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"{path}: invalid duration")
    return record


def inspect_run(directory, reference, manifest):
    directory = Path(directory)
    result = {"run": str(directory), "name": directory.name}
    if directory.exists() and not directory.is_dir():
        raise ValueError(f"{directory}: expected an experiment directory")
    if not directory.exists() or not any(
        p.name not in {".train.lock", ".DS_Store"} for p in directory.iterdir()
    ):
        return {**result, "status": "pending", "status_text": "待运行"}
    required = ("config.json", "best_threshold.json", "test_metrics.json", "test_predictions.csv", "test_errors.csv")
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise ValueError(f"{directory}: incomplete experiment, missing {', '.join(missing)}")
    config = read_json(directory / "config.json")
    threshold = read_json(directory / "best_threshold.json")
    saved = read_json(directory / "test_metrics.json")
    if not isinstance(config, dict) or not config:
        raise ValueError(f"{directory}/config.json: expected a non-empty object")
    if not isinstance(threshold, dict):
        raise ValueError(f"{directory}/best_threshold.json: expected an object")
    selected = threshold.get("threshold")
    val_f1 = threshold.get("val_f1")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           or not 0 <= v <= 1 for v in (selected, val_f1)):
        raise ValueError(f"{directory}: invalid validation threshold or val_f1")
    predictions = read_pairs(directory / "test_predictions.csv")
    needed = set(reference.columns) | {"score", "prediction", "correct"}
    if needed - set(predictions.columns):
        raise ValueError(f"{directory}: prediction CSV is missing source or result columns")
    if not predictions[list(reference.columns)].equals(reference):
        raise ValueError(f"{directory}: predictions do not match the reference test split and row order")
    for column in ("score", "prediction", "correct"):
        predictions[column] = pd.to_numeric(predictions[column], errors="raise")
    recomputed, checked = test_results(reference, predictions.score.to_numpy(), selected)
    for column in ("prediction", "correct"):
        if not np.array_equal(predictions[column].to_numpy(), checked[column].to_numpy()):
            raise ValueError(f"{directory}: {column} disagrees with scores and threshold")
    assert_matches(saved, recomputed, str(directory / "test_metrics.json"))
    # Also check that the error export is exactly the corresponding prediction rows.
    errors = pd.read_csv(directory / "test_errors.csv", keep_default_na=False,
                         dtype=predictions.dtypes.to_dict())
    expected_errors = predictions.loc[predictions.correct == 0].reset_index(drop=True)
    if list(errors.columns) != list(predictions.columns) or not errors.equals(expected_errors):
        raise ValueError(f"{directory}: test_errors.csv disagrees with predictions")
    provenance = "test_rows_verified; historical_train_val_hashes_unknown"
    if (directory / "data_manifest.json").exists():
        check_manifest(read_json(directory / "data_manifest.json"), manifest)
        provenance = "all_split_hashes_and_test_rows_verified"
    history = validate_history(directory / "history.json", threshold)
    environment = validate_environment(directory / "environment.json")
    if (directory / "val_metrics.json").exists():
        validation = read_json(directory / "val_metrics.json")
        assert_matches(validation, {"threshold": selected, "f1": val_f1},
                       str(directory / "val_metrics.json"))
    return {
        **result, "status": "completed", "status_text": "已完成",
        "method": config.get("method", "roberta_weighted" if config.get("weighted") else "roberta"),
        "metrics": recomputed, "best_threshold": threshold,
        "data_provenance": provenance, "config": config,
        "history": history, "environment": environment, "predictions": predictions,
    }


def comparison_rows(runs):
    rows = []
    for run in runs:
        base = {"experiment": run["name"], "run": run["run"], "status": run["status_text"]}
        if run["status"] == "pending":
            rows.append(base)
            continue
        base.update(method=run["method"], data_provenance=run["data_provenance"],
                    best_epoch=run["best_threshold"].get("epoch"),
                    val_f1=run["best_threshold"]["val_f1"])
        for policy, result in (("validation_f1", run["metrics"]), ("fixed_0.5", run["metrics"]["at_0_5"])):
            rows.append({**base, "threshold_policy": policy, "threshold": result["threshold"],
                         **{name: result[name] for name in METRIC_NAMES}})
    return rows


def render_plots(runs, output):
    # Use a writable cache and a non-interactive backend; never open a GUI.
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "similarity-check-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    completed = [run for run in runs if run["status"] == "completed"]
    produced = set()

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(output / name, dpi=180, bbox_inches="tight")
        plt.close(fig)
        produced.add(name)

    histories = [run for run in completed if run["history"]]
    if histories:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for run in histories:
            history = run["history"]
            epochs = [row["epoch"] for row in history]
            line, = axes[0].plot(epochs, [row["train_loss"] for row in history], "o-", label=run["name"])
            axes[1].plot(epochs, [row["f1"] for row in history], "o-", color=line.get_color(),
                         label=f'{run["name"]}: validation F1')
            axes[1].plot(epochs, [row["accuracy"] for row in history], "s--", color=line.get_color(),
                         label=f'{run["name"]}: validation accuracy')
        axes[0].set(title="Training loss (objective scales may differ)", ylabel="Loss")
        axes[1].set(title="Validation metrics", ylabel="Score")
        for ax in axes:
            ax.set_xlabel("Epoch")
            ax.set_xticks(sorted({row["epoch"] for run in histories for row in run["history"]}))
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
        save(fig, "training_curves.png")
    if completed:
        fig, axes = plt.subplots(1, len(completed), figsize=(4.5 * len(completed), 4.3), squeeze=False)
        for ax, run in zip(axes[0], completed):
            matrix = np.asarray(run["metrics"]["confusion_matrix"])
            ax.imshow(matrix, cmap="Blues")
            for (i, j), value in np.ndenumerate(matrix):
                ax.text(j, i, str(value), ha="center", va="center",
                        color="white" if value > matrix.max() / 2 else "black")
            ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Non-duplicate", "Duplicate"],
                   yticklabels=["Non-duplicate", "Duplicate"], xlabel="Predicted", ylabel="True",
                   title=f'{run["name"]}\nthreshold={run["metrics"]["threshold"]:.6g}')
        save(fig, "confusion_matrices.png")
        fig, ax = plt.subplots(figsize=(7, 5))
        for run in completed:
            predictions = run["predictions"]
            precision, recall, _ = precision_recall_curve(predictions.label, predictions.score)
            ax.plot(recall, precision,
                    label=f'{run["name"]} (AP={run["metrics"]["average_precision"]:.4f})')
        ax.set(xlabel="Recall", ylabel="Precision", title="Positive class: duplicate", xlim=(0, 1), ylim=(0, 1.01))
        ax.grid(alpha=0.2)
        ax.legend(loc="lower left", fontsize=8)
        save(fig, "pr_curves.png")
        relations = list(completed[0]["metrics"]["by_relation"])
        x = np.arange(len(relations))
        width = 0.8 / len(completed)
        fig, ax = plt.subplots(figsize=(11, 5))
        for i, run in enumerate(completed):
            ax.bar(x - 0.4 + width * (i + 0.5),
                   [run["metrics"]["by_relation"][name]["accuracy"] for name in relations],
                   width=width, label=run["name"])
        ax.set(xticks=x, xticklabels=[RELATION_NAMES.get(name, name) for name in relations],
               ylabel="Accuracy", title="Accuracy by relation (validation-selected threshold)", ylim=(0, 1.05))
        plt.setp(ax.get_xticklabels(), rotation=18, ha="right")
        ax.legend(fontsize=8)
        save(fig, "relation_accuracy.png")
    # Remove only this tool's stale figures when a previously available curve disappears.
    for name in set(PLOT_NAMES) - produced:
        (output / name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--splits", default="data/splits", help="Reference splits used to verify every completed run")
    parser.add_argument("--output", default="runs/comparison")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    protected = [Path(args.splits).resolve(), *(Path(path).resolve() for path in args.runs)]
    if any(output == path or path in output.parents or output in path.parents for path in protected):
        parser.error("--output must be separate from the input experiment and splits directories")
    if len({Path(path).resolve() for path in args.runs}) != len(args.runs):
        parser.error("--runs contains duplicate directories")
    try:
        manifest = data_manifest(args.splits)
        reference = read_pairs(Path(args.splits) / "test.csv")
        # Validate all sources before creating or changing comparison outputs.
        runs = [inspect_run(path, reference, manifest) for path in args.runs]
        output.mkdir(parents=True, exist_ok=True)
        render_plots(runs, output)
        columns = ["experiment", "run", "status", "method", "data_provenance", "best_epoch", "val_f1",
                   "threshold_policy", "threshold", *METRIC_NAMES]
        rows = pd.DataFrame(comparison_rows(runs), columns=columns)
        pending = output / "comparison.csv.tmp"
        rows.to_csv(pending, index=False, encoding="utf-8-sig")
        pending.replace(output / "comparison.csv")
        write_json(output / "comparison.json", {
            "reference_data_manifest": manifest,
            "runs": [{key: value for key, value in run.items() if key != "predictions"} for run in runs],
        })
        print(rows.astype(object).where(rows.notna(), "").to_string(index=False))
        print(f"Saved verified comparisons to {output}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Experiment verification failed: {exc}\n")


if __name__ == "__main__":
    main()
