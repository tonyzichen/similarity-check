"""Durable successful results and payload fingerprints, with bounded inference."""

import hashlib
import json
import math
import sqlite3
import threading
from contextlib import closing


class ServiceError(Exception):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message


class ComparisonService:
    def __init__(self, predictor, settings):
        self.predictor = predictor
        self.database = settings.database
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.slots = threading.BoundedSemaphore(settings.max_inflight)
        self.lock = threading.Lock()
        with closing(self.connect()) as connection, connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS comparisons (
                id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, result TEXT
            )""")

    def connect(self):
        return sqlite3.connect(self.database, timeout=0.1)

    def compare(self, request_id, text_a, text_b):
        fingerprint = hashlib.sha256(json.dumps(
            [text_a, text_b], ensure_ascii=False, separators=(",", ":"),
        ).encode()).hexdigest()
        if not self.slots.acquire(blocking=False):
            raise ServiceError(503, "SERVICE_BUSY", "服务繁忙，请稍后使用原 id 重试")
        try:
            with self.lock:
                try:
                    return self._compare(request_id, fingerprint, text_a, text_b)
                except sqlite3.Error:
                    raise ServiceError(503, "STORAGE_UNAVAILABLE", "幂等存储暂不可用") from None
        finally:
            self.slots.release()

    def _compare(self, request_id, fingerprint, text_a, text_b):
        # The transaction also serializes concurrent instances sharing this DB.
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT fingerprint, result FROM comparisons WHERE id = ?", (request_id,),
            ).fetchone()
            if row is not None:
                if row[0] != fingerprint:
                    raise ServiceError(409, "IDEMPOTENCY_KEY_REUSED", "同一 id 不得用于不同请求内容")
                if row[1] is not None:
                    return json.loads(row[1])
            else:
                connection.execute(
                    "INSERT INTO comparisons(id, fingerprint) VALUES (?, ?)", (request_id, fingerprint),
                )
            try:
                score = float(self.predictor.predict(text_a, text_b))
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("Invalid model score")
            except Exception:
                # Keep the ID/content binding, but failures never become a verdict.
                connection.commit()
                raise ServiceError(503, "INFERENCE_FAILED", "本次未取得有效判定，请使用原 id 重试") from None
            result = {
                "is_duplicate": score >= self.predictor.threshold,
                "duplicate_score": score,
                "threshold": self.predictor.threshold,
                "model_version": self.predictor.model_version,
            }
            connection.execute(
                "UPDATE comparisons SET result = ? WHERE id = ?",
                (json.dumps(result, ensure_ascii=False, allow_nan=False), request_id),
            )
            connection.commit()
            return result
        finally:
            connection.close()
