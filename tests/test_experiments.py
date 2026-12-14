"""Exercise saved-result verification and feature math without fitting any model."""

import argparse
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from baseline import pair_features
from experiment_utils import (
    check_manifest, data_manifest, metrics, prepare_manifest, read_json, read_pairs,
    read_splits, record_run, select_threshold, write_json, write_test_results,
)
from summarize import comparison_rows, inspect_run, validate_environment


class PairFeaturesTests(unittest.TestCase):
    def test_sparse_shape_values_symmetry_and_no_input_mutation(self):
        left = sparse.csr_matrix([[0, 1, 2], [3, 0, 0]], dtype=np.float32)
        right = sparse.csr_matrix([[1, 1, 0], [1, 2, 0]], dtype=np.float32)
        left_original, right_original = left.copy(), right.copy()
        actual = pair_features(left, right)
        expected = sparse.csr_matrix([[1, 0, 2, 0, 1, 0], [2, 2, 0, 3, 0, 0]], dtype=np.float32)
        self.assertTrue(sparse.isspmatrix_csr(actual))
        self.assertEqual(actual.shape, (2, 6))
        self.assertEqual((actual != expected).nnz, 0)
        self.assertEqual((actual != pair_features(right, left)).nnz, 0)
        self.assertEqual((left != left_original).nnz, 0)
        self.assertEqual((right != right_original).nnz, 0)

    def test_reject_dense_or_mismatched_inputs(self):
        with self.assertRaises(TypeError):
            pair_features(np.zeros((2, 3)), sparse.csr_matrix((2, 3)))
        with self.assertRaises(ValueError):
            pair_features(sparse.csr_matrix((2, 3)), sparse.csr_matrix((2, 4)))


class MetricsTests(unittest.TestCase):
    def test_threshold_boundary_and_confusion_orientation(self):
        result = metrics([0, 0, 1, 1], [0.1, 0.5, 0.4, 0.9], 0.5)
        self.assertEqual(result["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(result["f1"], 0.5)

    def test_threshold_maximizes_f1_on_provided_validation_scores(self):
        y, scores = np.array([0, 1, 0, 1]), np.array([0.1, 0.2, 0.3, 0.4])
        candidates = np.unique(scores)
        expected = max(candidates, key=lambda t: metrics(y, scores, t)["f1"])
        self.assertEqual(select_threshold(y, scores), expected)

    def test_reject_invalid_scores_and_single_class(self):
        for scores in ([0.2, float("nan")], [0.2, 1.2], [0.2]):
            with self.assertRaises(ValueError):
                metrics([0, 1], scores, 0.5)
        with self.assertRaises(ValueError):
            metrics([0, 0], [0.2, 0.3], 0.5)


class SavedExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.splits = self.root / "splits"
        self.splits.mkdir()
        for split in ("train", "val", "test"):
            pd.DataFrame({
                "group_id": [f"{split}:{i}" for i in range(4)],
                "text_a": [f"{split} original {i}" for i in range(4)],
                "text_b": [f"{split} variant {i}" for i in range(4)],
                "label": [0, 1, 0, 1],
                "relation_type": ["同模板变式", "语义相同", "同模板变式", "语义相同"],
                "split_group": [f"{split}:{i}" for i in range(4)],
            }).to_csv(self.splits / f"{split}.csv", index=False, encoding="utf-8-sig")
        self.reference = read_pairs(self.splits / "test.csv")
        self.manifest = data_manifest(self.splits)
        self.run = self.root / "legacy"
        self.run.mkdir()
        write_json(self.run / "config.json", {"weighted": False})
        write_json(self.run / "best_threshold.json", {"threshold": 0.5, "val_f1": 0.8})
        write_test_results(self.run, self.reference, [0.1, 0.7, 0.8, 0.3], 0.5)

    def inspect(self):
        return inspect_run(self.run, self.reference, self.manifest)

    def test_legacy_missing_environment_and_timing_is_supported(self):
        write_json(self.run / "best_threshold.json", {"epoch": 2, "threshold": 0.5, "val_f1": 0.8})
        write_json(self.run / "history.json", [
            {"epoch": 1, "train_loss": 0.3, "f1": 0.7, "accuracy": 0.8, "threshold": 0.4},
            {"epoch": 2, "train_loss": 0.2, "f1": 0.8, "accuracy": 0.9, "threshold": 0.5},
        ])
        run = self.inspect()
        self.assertEqual(run["status"], "completed")
        self.assertIsNone(run["environment"])
        self.assertNotIn("epoch_seconds", run["history"][0])
        self.assertIn("historical_train_val_hashes_unknown", run["data_provenance"])

    def test_missing_or_empty_experiment_is_pending_without_numeric_results(self):
        for path in (self.root / "missing", self.root / "empty"):
            if path.name == "empty":
                path.mkdir()
            run = inspect_run(path, self.reference, self.manifest)
            row = comparison_rows([run])[0]
            self.assertEqual(row["status"], "待运行")
            self.assertNotIn("f1", row)

    def test_corrupt_json_fails(self):
        (self.run / "test_metrics.json").write_text("{broken", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Cannot read"):
            self.inspect()

    def test_incomplete_experiment_fails(self):
        (self.run / "test_metrics.json").unlink()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.inspect()

    def test_mismatched_prediction_text_fails(self):
        path = self.run / "test_predictions.csv"
        frame = read_pairs(path)
        frame.loc[0, "text_a"] = "different test data"
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "reference test split"):
            self.inspect()

    def test_mismatched_metrics_or_error_export_fails(self):
        path = self.run / "test_metrics.json"
        original = read_json(path)
        changed = {**original, "f1": 0.99}
        write_json(path, changed)
        with self.assertRaisesRegex(ValueError, "recalculated"):
            self.inspect()
        write_json(path, original)
        pd.read_csv(self.run / "test_errors.csv").iloc[:0].to_csv(self.run / "test_errors.csv", index=False)
        with self.assertRaisesRegex(ValueError, "test_errors.csv"):
            self.inspect()

    def test_zero_errors_export_is_valid(self):
        write_test_results(self.run, self.reference, [0.1, 0.9, 0.2, 0.8], 0.5)
        self.assertEqual(self.inspect()["metrics"]["accuracy"], 1.0)

    def test_data_hashes_detect_changed_training_data(self):
        write_json(self.run / "data_manifest.json", self.manifest)
        self.assertIn("all_split_hashes", self.inspect()["data_provenance"])
        with (self.splits / "train.csv").open("a") as handle:
            handle.write("\n")
        changed = data_manifest(self.splits)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            check_manifest(self.manifest, changed)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            inspect_run(self.run, self.reference, changed)

    def test_legacy_resume_does_not_backfill_original_hashes(self):
        prepare_manifest(self.run, self.manifest, resumed=True)
        self.assertFalse((self.run / "data_manifest.json").exists())

    def test_exact_text_leakage_is_rejected(self):
        frame = read_pairs(self.splits / "train.csv")
        frame.loc[0, "text_a"] = self.reference.loc[0, "text_a"]
        frame.to_csv(self.splits / "train.csv", index=False)
        with self.assertRaisesRegex(ValueError, "text leakage"):
            read_splits(self.splits)

    def test_run_record_appends_sessions_and_preserves_unknown_prior_runtime(self):
        with patch("experiment_utils.runtime_environment", return_value={"device": "cpu"}):
            with record_run(self.run, "cpu", resumed_from_epoch=2):
                pass
            with self.assertRaises(RuntimeError):
                with record_run(self.run, "cpu", resumed_from_epoch=3):
                    raise RuntimeError("fixture failure")
        record = read_json(self.run / "environment.json")
        self.assertTrue(record["prior_runtime_unknown"])
        self.assertEqual([s["status"] for s in record["sessions"]], ["completed", "failed"])
        self.assertAlmostEqual(record["recorded_seconds"], sum(s["seconds"] for s in record["sessions"]))

    def test_hard_killed_run_keeps_unknown_duration_on_resume(self):
        write_json(self.run / "environment.json", {
            "schema_version": 1, "prior_runtime_unknown": False,
            "sessions": [{"status": "running", "environment": {"device": "cpu"}}],
        })
        with patch("experiment_utils.runtime_environment", return_value={"device": "cpu"}):
            with record_run(self.run, "cpu", resumed_from_epoch=1):
                pass
        record = validate_environment(self.run / "environment.json")
        self.assertEqual(record["sessions"][0]["status"], "interrupted")
        self.assertIsNone(record["sessions"][0]["seconds"])
        self.assertTrue(record["prior_runtime_unknown"])

    def test_inconsistent_threshold_and_saved_predictions_fail(self):
        path = self.run / "test_predictions.csv"
        frame = read_pairs(path)
        frame.loc[0, "prediction"] = 1
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "prediction disagrees"):
            self.inspect()

    def test_inconsistent_history_best_epoch_fails(self):
        write_json(self.run / "best_threshold.json", {"epoch": 1, "threshold": 0.5, "val_f1": 0.8})
        write_json(self.run / "history.json", [
            {"epoch": 1, "train_loss": 0.2, "f1": 0.8, "accuracy": 0.9, "threshold": 0.5},
            {"epoch": 2, "train_loss": 0.1, "f1": 0.9, "accuracy": 0.95, "threshold": 0.6},
        ])
        with self.assertRaisesRegex(ValueError, "best_threshold.json.epoch"):
            self.inspect()

    def test_training_setup_accepts_legacy_checkpoint_without_loading_weights(self):
        import train

        args = argparse.Namespace(
            splits=str(self.splits), output=str(self.run), model="unused-in-test", epochs=2,
            batch_size=8, accum=4, max_length=256, lr=2e-5, seed=42, weighted=False,
        )
        checkpoint = {"args": vars(args).copy(), "device": "cpu", "history": [{"epoch": 1}]}
        (self.run / "checkpoint.pt").touch()
        # Only the pre-training compatibility path is exercised. No real checkpoint
        # is deserialized, model initialized, optimizer stepped, or classifier fitted.
        with patch.object(train.torch, "load", return_value=checkpoint), \
                patch.object(train.torch.cuda, "is_available", return_value=False), \
                patch.object(train.torch.backends.mps, "is_available", return_value=False), \
                patch.object(train, "fit") as fit, \
                patch("experiment_utils.runtime_environment", return_value={"device": "cpu"}):
            train.train(args, self.run)
        fit.assert_called_once()
        self.assertIs(fit.call_args.args[3], checkpoint)
        self.assertIsNone(fit.call_args.args[-1])
        self.assertFalse((self.run / "data_manifest.json").exists())

    def test_changed_checkpoint_data_blocks_training_setup(self):
        import train

        args = argparse.Namespace(seed=42, splits=str(self.splits))
        checkpoint = {
            "args": vars(args).copy(), "device": "cpu", "history": [{"epoch": 1}],
            "data_manifest": self.manifest,
        }
        (self.run / "checkpoint.pt").touch()
        with (self.splits / "train.csv").open("a") as handle:
            handle.write("\n")
        with patch.object(train.torch, "load", return_value=checkpoint), \
                patch.object(train.torch.cuda, "is_available", return_value=False), \
                patch.object(train.torch.backends.mps, "is_available", return_value=False), \
                patch.object(train, "fit") as fit:
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                train.train(args, self.run)
        fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
