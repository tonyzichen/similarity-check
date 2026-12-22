from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import tempfile
import threading
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient

from web.app import create_app
from web.config import Settings
from web.service import ComparisonService, ServiceError


class FakePredictor:
    model_version = "test-model-v1"
    threshold = 0.72

    def __init__(self):
        self.calls = 0
        self.score = 0.91

    def predict(self, a, b):
        self.calls += 1
        if isinstance(self.score, Exception):
            raise self.score
        return self.score


class ApiTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.settings = Settings(database=Path(directory.name) / "results.sqlite3", api_token="test-secret")
        self.predictor = FakePredictor()
        self.client = self.enterContext(TestClient(create_app(self.settings, lambda _: self.predictor)))
        self.headers = {"Authorization": "Bearer test-secret"}
        self.payload = {"id": str(uuid4()), "text_a": "什么是机会成本？", "text_b": "机会成本的含义是什么？"}

    def post(self, payload=None, **kwargs):
        return self.client.post(
            "/v1/question-pairs/compare", content=json.dumps(self.payload if payload is None else payload),
            headers=self.headers | {"Content-Type": "application/json"}, **kwargs,
        )

    def test_contract_and_replay(self):
        first = self.post()
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json(), {
            "id": self.payload["id"], "code": "OK", "message": "判重完成",
            "data": {"is_duplicate": True, "duplicate_score": .91, "threshold": .72, "model_version": "test-model-v1"},
        })
        self.predictor.score = .01
        self.assertEqual(self.post().json(), first.json())
        self.assertEqual(self.predictor.calls, 1)
        self.assertEqual(first.headers["cache-control"], "no-store")

    def test_conflict_and_exact_content_binding(self):
        self.post()
        for changed in (self.payload | {"text_a": "另一道题"}, self.payload | {"text_a": " " + self.payload["text_a"]}):
            result = self.post(changed)
            self.assertEqual(result.status_code, 409)
            self.assertEqual(result.json()["code"], "IDEMPOTENCY_KEY_REUSED")
            self.assertIsNone(result.json()["data"])

    def test_replay_survives_restart_and_model_change(self):
        original = self.post().json()
        other = FakePredictor()
        other.model_version = "test-model-v2"
        with TestClient(create_app(self.settings, lambda _: other)) as client:
            result = client.post("/v1/question-pairs/compare", json=self.payload, headers=self.headers)
            self.assertEqual(result.json(), original)
        self.assertEqual(other.calls, 0)

    def test_failures_do_not_cache_non_duplicate_and_allow_retry(self):
        for invalid in (RuntimeError("private input must not be exposed"), float("nan"), float("inf"), -1, 2):
            self.payload["id"] = str(uuid4())
            self.predictor.score = invalid
            failed = self.post()
            self.assertEqual(failed.status_code, 503)
            self.assertEqual(failed.json()["code"], "INFERENCE_FAILED")
            self.assertIsNone(failed.json()["data"])
            self.assertNotIn("private", failed.text)
            self.assertEqual(self.post(self.payload | {"text_b": "变更"}).status_code, 409)
            self.predictor.score = .2
            retried = self.post()
            self.assertEqual(retried.status_code, 200)
            self.assertFalse(retried.json()["data"]["is_duplicate"])

    def test_threshold_boundary(self):
        self.predictor.score = self.predictor.threshold
        self.assertTrue(self.post().json()["data"]["is_duplicate"])

    def test_invalid_inputs(self):
        for changes in ({"id": None}, {"id": "bad"}, {"id": "\ud800"}, {"text_a": " \n"}, {"text_b": 123}, {"text_a": "题" * 10001}, {"text_a": "\ud800"}, {"unknown": True}):
            result = self.post(self.payload | changes)
            self.assertIn(result.status_code, (400, 413))
            self.assertIsNone(result.json()["data"])
        missing = self.post({"text_a": "a", "text_b": "b"})
        self.assertIsNone(missing.json()["id"])
        invalid = self.client.post("/v1/question-pairs/compare", content="{", headers=self.headers | {"Content-Type": "application/json"})
        self.assertEqual(invalid.status_code, 400)
        self.assertIsNone(invalid.json()["id"])
        self.assertEqual(self.predictor.calls, 0)

    def test_duplicate_json_keys_rejected(self):
        result = self.client.post(
            "/v1/question-pairs/compare", content='{"id":"a","id":"b"}',
            headers=self.headers | {"Content-Type": "application/json"},
        )
        self.assertEqual(result.status_code, 400)
        self.assertIsNone(result.json()["id"])

    def test_auth_content_type_and_body_limits(self):
        for authorization in (None, "Bearer wrong", "Basic test-secret"):
            result = self.client.post("/v1/question-pairs/compare", json=self.payload, headers={} if authorization is None else {"Authorization": authorization})
            self.assertEqual(result.status_code, 401)
            self.assertIsNone(result.json()["id"])
        result = self.client.post("/v1/question-pairs/compare", content="{}", headers=self.headers)
        self.assertEqual(result.status_code, 415)
        result = self.client.post("/v1/question-pairs/compare", content=" " * (self.settings.max_body_bytes + 1), headers=self.headers | {"Content-Type": "application/json"})
        self.assertEqual(result.status_code, 413)
        self.assertEqual(self.predictor.calls, 0)

    def test_canonical_uuid_echoes_original(self):
        self.post()
        uppercase = self.post(self.payload | {"id": self.payload["id"].upper()})
        self.assertEqual(uppercase.json()["id"], self.payload["id"].upper())
        self.assertEqual(self.predictor.calls, 1)

    def test_health_and_unknown_route(self):
        self.assertEqual(self.client.get("/healthz").json()["status"], "ok")
        result = self.client.get("/nonexistent")
        self.assertEqual(result.status_code, 404)
        self.assertIsNone(result.json()["data"])

    def test_concurrent_same_id_runs_inference_once(self):
        service = ComparisonService(self.predictor, self.settings)
        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = [executor.submit(service.compare, self.payload["id"], "a", "b") for _ in range(6)]
            results = [future.result() for future in futures]
        self.assertTrue(all(result == results[0] for result in results))
        self.assertEqual(self.predictor.calls, 1)

    def test_bounded_inflight(self):
        service = ComparisonService(self.predictor, Settings(
            database=self.settings.database, api_token="secret", max_inflight=1,
        ))
        entered, release = threading.Event(), threading.Event()
        def blocking(a, b):
            entered.set()
            release.wait(5)
            return .91
        self.predictor.predict = blocking
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(service.compare, str(uuid4()), "a", "b")
            self.assertTrue(entered.wait(5))
            try:
                with self.assertRaises(ServiceError) as context:
                    service.compare(str(uuid4()), "c", "d")
                self.assertEqual(context.exception.code, "SERVICE_BUSY")
            finally:
                release.set()
            future.result()

    def test_missing_auth_configuration_fails(self):
        with self.assertRaisesRegex(ValueError, "DUPLICATE_API_TOKEN"):
            Settings()


if __name__ == "__main__":
    unittest.main()
