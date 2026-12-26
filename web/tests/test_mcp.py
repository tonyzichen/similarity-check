from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient

from web.app import MCP_AVAILABLE, create_app
from web.config import Settings
from web.tests.test_api import FakePredictor


PROTOCOL_VERSION = "2025-11-25"
REST_PATH = "/v1/question-pairs/compare"


@unittest.skipUnless(MCP_AVAILABLE, "MCP requires Python 3.11+")
class McpTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.settings = Settings(
            database=Path(directory) / "results.sqlite3", api_token="test-secret", max_inflight=1,
        )
        self.predictor = FakePredictor()
        self.app = create_app(self.settings, lambda _: self.predictor)
        self.client = self.enterContext(TestClient(self.app))
        self.headers = {
            "Authorization": "Bearer test-secret",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
        }
        self.payload = {"id": str(uuid4()), "text_a": "什么是机会成本？", "text_b": "机会成本的含义是什么？"}

    def rpc(self, method, params=None, *, request_id=1, headers=None):
        message = {"jsonrpc": "2.0", "method": method}
        if request_id is not None:
            message["id"] = request_id
        if params is not None:
            message["params"] = params
        return self.client.post("/mcp", json=message, headers=self.headers if headers is None else headers)

    def initialize(self, version=PROTOCOL_VERSION):
        response = self.rpc("initialize", {
            "protocolVersion": version, "capabilities": {},
            "clientInfo": {"name": "integration-test", "version": "1"},
        })
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("mcp-session-id", response.headers)
        result = response.json()["result"]
        self.assertEqual(result["protocolVersion"], version)
        self.assertIn("tools", result["capabilities"])
        initialized = self.rpc("notifications/initialized", request_id=None)
        self.assertEqual(initialized.status_code, 202)

    def call(self, arguments, name="compare_question_pair"):
        response = self.rpc("tools/call", {"name": name, "arguments": arguments})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        result = response.json()["result"]
        self.assertEqual(json.loads(result["content"][0]["text"]), result["structuredContent"])
        return result

    def test_initialize_list_and_call(self):
        self.initialize()
        response = self.rpc("tools/list")
        self.assertEqual(response.status_code, 200)
        tools = response.json()["result"]["tools"]
        self.assertEqual([tool["name"] for tool in tools], ["compare_question_pair"])
        schema = tools[0]["inputSchema"]
        self.assertEqual(set(schema["required"]), {"id", "text_a", "text_b"})
        self.assertEqual(schema["properties"]["id"]["format"], "uuid")
        self.assertFalse(schema["additionalProperties"])
        rest_operation = self.client.get("/openapi.json").json()["paths"][REST_PATH]["post"]
        self.assertEqual(schema, rest_operation["requestBody"]["content"]["application/json"]["schema"])
        result = self.call(self.payload)
        self.assertFalse(result["isError"])
        self.assertEqual(result["structuredContent"], {
            "id": self.payload["id"], "code": "OK", "message": "判重完成",
            "data": {"is_duplicate": True, "duplicate_score": .91, "threshold": .72, "model_version": "test-model-v1"},
        })

    def test_rest_then_mcp_reuses_result_and_rejects_conflict(self):
        self.initialize()
        first = self.client.post(REST_PATH, json=self.payload, headers=self.headers)
        self.assertEqual(first.status_code, 200)
        self.predictor.score = .01
        replay = self.call(self.payload)
        self.assertFalse(replay["isError"])
        self.assertEqual(replay["structuredContent"], first.json())
        uppercase_id = self.payload["id"].upper()
        self.assertEqual(self.call(self.payload | {"id": uppercase_id})["structuredContent"],
                         first.json() | {"id": uppercase_id})
        conflict = self.call(self.payload | {"text_b": "另一道题"})
        self.assertTrue(conflict["isError"])
        self.assertEqual(conflict["structuredContent"]["code"], "IDEMPOTENCY_KEY_REUSED")
        self.assertIsNone(conflict["structuredContent"]["data"])
        self.assertEqual(self.predictor.calls, 1)

    def test_mcp_then_rest_reuses_result_and_rejects_conflict(self):
        first = self.call(self.payload)
        replay = self.client.post(REST_PATH, json=self.payload, headers=self.headers)
        self.assertEqual(replay.status_code, 200)
        self.assertEqual(replay.json(), first["structuredContent"])
        conflict = self.client.post(REST_PATH, json=self.payload | {"text_b": "变更"}, headers=self.headers)
        self.assertEqual(conflict.status_code, 409)
        self.assertEqual(conflict.json()["code"], "IDEMPOTENCY_KEY_REUSED")
        self.assertEqual(self.predictor.calls, 1)

    def test_every_mcp_request_requires_bearer(self):
        for path in ("/mcp", "/mcp/"):
            for method in ("POST", "GET", "DELETE", "OPTIONS"):
                for token in ("", "Bearer wrong", "Basic test-secret"):
                    with self.subTest(path=path, method=method, token=token):
                        denied = self.client.request(
                            method, path, headers=self.headers | {"Authorization": token}, follow_redirects=False,
                        )
                        self.assertEqual(denied.status_code, 401)
                        self.assertEqual(denied.headers["www-authenticate"], "Bearer")
                        self.assertEqual(denied.json()["code"], "UNAUTHORIZED")
        denied = self.rpc("initialize", headers={})
        self.assertEqual(denied.status_code, 401)
        self.assertEqual(self.predictor.calls, 0)

    def test_http_body_limit_and_origin(self):
        headers = self.headers | {"Content-Type": "application/json"}
        oversized = " " * (self.settings.max_body_bytes + 1)
        for body in (oversized, iter([oversized[:65536].encode(), oversized[65536:].encode()])):
            response = self.client.post("/mcp", content=body, headers=headers)
            self.assertEqual(response.status_code, 413)
            self.assertEqual(response.json()["code"], "PAYLOAD_TOO_LARGE")
        denied = self.rpc("tools/list", headers=self.headers | {"Origin": "https://example.invalid"})
        self.assertEqual(denied.status_code, 403)
        self.assertEqual(self.predictor.calls, 0)

    def test_validation_matches_rest(self):
        for change in (
            {"id": "invalid-id"}, {"text_a": " \n"}, {"text_b": 123}, {"text_a": "题" * 10001},
            {"text_a": "\ud800"}, {"unknown": True},
        ):
            with self.subTest(fields=tuple(change)):
                payload = self.payload | change
                rest = self.client.post(REST_PATH, content=json.dumps(payload),
                                        headers=self.headers | {"Content-Type": "application/json"})
                # Encode escaped Unicode explicitly so HTTPX does not reject it first.
                mcp = self.client.post("/mcp", content=json.dumps({
                    "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "compare_question_pair", "arguments": payload},
                }), headers=self.headers | {"Content-Type": "application/json"}).json()["result"]
                self.assertTrue(mcp["isError"])
                self.assertEqual(mcp["structuredContent"]["code"], rest.json()["code"])
                self.assertIsNone(mcp["structuredContent"]["data"])
        self.assertEqual(self.predictor.calls, 0)

    def test_tool_and_protocol_errors_do_not_echo_inputs_or_exceptions(self):
        private = "private-question-or-exception"
        self.predictor.score = RuntimeError(private)
        with self.assertLogs(level="DEBUG") as logs:
            failed = self.call(self.payload | {"text_a": private})
            self.assertTrue(failed["isError"])
            self.assertEqual(failed["structuredContent"]["code"], "INFERENCE_FAILED")
            missing = self.call(self.payload, name=private)
            self.assertTrue(missing["isError"])
            self.assertEqual(missing["structuredContent"]["code"], "UNKNOWN_TOOL")
            invalid = self.rpc("tools/call", {"name": 123, "arguments": {"text_a": private}})
            self.assertIn("error", invalid.json())
            invalid_id = self.client.post("/mcp", content=json.dumps({
                "jsonrpc": "2.0", "id": "\ud800", "method": "tools/list",
            }), headers=self.headers | {"Content-Type": "application/json"})
            self.assertEqual(invalid_id.status_code, 400)
            self.assertIsNone(invalid_id.json()["id"])
            version = self.rpc("tools/list", headers=self.headers | {"MCP-Protocol-Version": private})
            self.assertEqual(version.status_code, 400)
        observed = str((failed, missing, invalid.text, version.text, logs.output))
        for value in (private, self.settings.api_token, self.payload["text_a"], self.payload["text_b"]):
            self.assertNotIn(value, observed)

    def test_cross_protocol_inflight_limit(self):
        entered, release = threading.Event(), threading.Event()

        def blocking(text_a, text_b):
            entered.set()
            release.wait(5)
            return .91

        self.predictor.predict = blocking
        with ThreadPoolExecutor(max_workers=1) as executor:
            rest = executor.submit(self.client.post, REST_PATH, json=self.payload, headers=self.headers)
            try:
                self.assertTrue(entered.wait(5))
                result = self.call(self.payload | {"id": str(uuid4())})
                self.assertTrue(result["isError"])
                self.assertEqual(result["structuredContent"]["code"], "SERVICE_BUSY")
            finally:
                release.set()
            self.assertEqual(rest.result().status_code, 200)
