"""Character TF-IDF and logistic-regression baseline. Training is opt-in via main()."""

import argparse
import gc
import json
from pathlib import Path
import time
import warnings

from filelock import FileLock
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from experiment_utils import (
    data_manifest, metrics, prepare_manifest, read_splits, record_run,
    select_threshold, write_json, write_test_results,
)


def pair_features(left, right):
    """Order-invariant [|a-b|, a*b] features, without densifying either input."""
    if not sparse.issparse(left) or not sparse.issparse(right):
        raise TypeError("Pair features require sparse matrices")
    if left.shape != right.shape:
        raise ValueError("Pair feature matrices must have the same shape")
    difference = (left - right).tocsr()
    difference.data = np.abs(difference.data)
    difference.eliminate_zeros()
    product = left.multiply(right)
    return sparse.hstack((difference, product), format="csr", dtype=np.float32)


def feature_batches(vectorizer, frame, batch_size=8192):
    for start in range(0, len(frame), batch_size):
        batch = frame.iloc[start:start + batch_size]
        yield pair_features(
            vectorizer.transform(batch.text_a), vectorizer.transform(batch.text_b)
        )


def predict_scores(vectorizer, classifier, frame):
    positive = list(classifier.classes_).index(1)
    return np.concatenate([
        classifier.predict_proba(features)[:, positive]
        for features in feature_batches(vectorizer, frame)
    ])


def run(args, out):
    # A partial baseline cannot be resumed; never overwrite an earlier experiment.
    existing = [p.name for p in out.iterdir() if p.name not in {".train.lock", ".DS_Store"}]
    if existing:
        raise FileExistsError(f"{out} is not empty; choose a new --output directory")
    data = read_splits(args.splits)
    manifest = data_manifest(args.splits)
    prepare_manifest(out, manifest)
    config = {
        **vars(args), "method": "tfidf_logistic_regression", "device": "cpu",
        "tfidf": {"analyzer": "char", "ngram_range": [2, 4], "max_features": 100000,
                  "min_df": 2, "sublinear_tf": True, "dtype": "float32"},
        "pair_features": ["absolute_difference", "elementwise_product"],
        "classifier": {"C": 1.0, "solver": "liblinear", "max_iter": 1000},
        "train_labels": {str(k): int(v) for k, v in data["train"].label.value_counts().items()},
    }
    write_json(out / "config.json", config)
    with record_run(out, "cpu") as session:
        phase = time.perf_counter()
        vectorizer = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 4), max_features=100000,
            min_df=2, sublinear_tf=True, dtype=np.float32,
        )
        # Each training text contributes once. Validation/test never enter fit().
        train_texts = pd.unique(pd.concat(
            [data["train"].text_a, data["train"].text_b], ignore_index=True
        ))
        vectorizer.fit(train_texts)
        features = sparse.vstack(list(feature_batches(vectorizer, data["train"])), format="csr")
        session["vectorization_seconds"] = time.perf_counter() - phase
        del train_texts
        classifier = LogisticRegression(C=1.0, solver="liblinear", max_iter=1000, random_state=args.seed)
        phase = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            classifier.fit(features, data["train"].label.to_numpy())
        session["fit_seconds"] = time.perf_counter() - phase
        del features
        gc.collect()
        phase = time.perf_counter()
        val_scores = predict_scores(vectorizer, classifier, data["val"])
        threshold = select_threshold(data["val"].label.to_numpy(), val_scores)
        val_metrics = metrics(data["val"].label.to_numpy(), val_scores, threshold)
        val_metrics["at_0_5"] = metrics(data["val"].label.to_numpy(), val_scores, 0.5)
        session["validation_seconds"] = time.perf_counter() - phase
        write_json(out / "val_metrics.json", val_metrics)
        write_json(out / "best_threshold.json", {
            "threshold": threshold, "val_f1": val_metrics["f1"], "selection": "validation_f1",
        })
        pending = out / "model.joblib.tmp"
        joblib.dump({"vectorizer": vectorizer, "classifier": classifier,
                     "pair_features": config["pair_features"], "threshold": threshold}, pending)
        pending.replace(out / "model.joblib")
        # Model and threshold are fixed before the test set is evaluated.
        phase = time.perf_counter()
        test_scores = predict_scores(vectorizer, classifier, data["test"])
        result = write_test_results(out, data["test"], test_scores, threshold)
        session["test_seconds"] = time.perf_counter() - phase
        print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", default="data/splits")
    parser.add_argument("--output", default="runs/b1_tfidf_122")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = Path(args.output)
    if out.resolve() == Path(args.splits).resolve() or out.resolve() in Path(args.splits).resolve().parents:
        parser.error("--output must not be the splits directory or its parent")
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(out / ".train.lock", timeout=0):
        run(args, out)


if __name__ == "__main__":
    main()
