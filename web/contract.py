"""The single-pair contract shared by REST and MCP."""

import hmac
import json
import logging
import time
from uuid import UUID

from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .service import ServiceError

logger = logging.getLogger("web.compare")

PAIR_INPUT_SCHEMA = {
    "type": "object",
    "required": ["id", "text_a", "text_b"],
    "additionalProperties": False,
    "properties": {
        "id": {"type": "string", "format": "uuid"},
        "text_a": {"type": "string", "minLength": 1},
        "text_b": {"type": "string", "minLength": 1},
    },
}


def envelope(request_id, code, message, data=None):
    return {"id": request_id, "code": code, "message": message, "data": data}


def rest_response(status, payload):
    headers = {"Cache-Control": "no-store"}
    if status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    if status == 503:
        headers["Retry-After"] = "1"
    return JSONResponse(status_code=status, headers=headers, content=payload)


def require_token(headers, expected):
    scheme, _, token = headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(token.encode(), expected.encode()):
        raise ServiceError(401, "UNAUTHORIZED", "缺少或无效的 Bearer 凭据")


def json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


async def read_json(request, max_body_bytes):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise ServiceError(415, "UNSUPPORTED_MEDIA_TYPE", "请求须使用 application/json")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > max_body_bytes:
            raise ServiceError(413, "PAYLOAD_TOO_LARGE", "请求体超过大小限制")
        body.extend(chunk)
    try:
        return json.loads(body, object_pairs_hook=json_object), bytes(body)
    except (ValueError, RecursionError):
        raise ServiceError(400, "INVALID_REQUEST", "请求不是有效 JSON") from None


async def compare_payload(service, settings, payload, *, echo_invalid_id=False):
    started = time.perf_counter()
    request_id = canonical_id = None
    model_version = service.predictor.model_version
    code = "INTERNAL_ERROR"
    try:
        raw_id = payload.get("id") if isinstance(payload, dict) else None
        try:
            if not isinstance(raw_id, str):
                raise ValueError
            raw_id.encode("utf-8")
            if echo_invalid_id:
                request_id = raw_id
            # Canonicalize storage keys and preserve valid caller IDs in responses.
            canonical_id = str(UUID(raw_id))
            request_id = raw_id
        except ValueError:
            raise ServiceError(400, "INVALID_REQUEST", "id 必须为 UUID 字符串") from None
        if payload.keys() - PAIR_INPUT_SCHEMA["properties"].keys():
            raise ServiceError(400, "INVALID_REQUEST", "请求仅支持 id、text_a 和 text_b 字段")
        for field in ("text_a", "text_b"):
            value = payload.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ServiceError(400, "INVALID_REQUEST", f"{field} 必须为非空字符串")
            if len(value) > settings.max_text_chars:
                raise ServiceError(413, "PAYLOAD_TOO_LARGE", f"{field} 超过长度限制")
            try:
                value.encode("utf-8")
            except UnicodeError:
                raise ServiceError(400, "INVALID_REQUEST", f"{field} 含无效 Unicode 字符") from None
        result = await run_in_threadpool(
            service.compare, canonical_id, payload["text_a"], payload["text_b"],
        )
        model_version = result["model_version"]
        code = "OK"
        return 200, envelope(request_id, code, "判重完成", result)
    except ServiceError as exc:
        code = exc.code
        return exc.status, envelope(request_id, code, exc.message)
    except Exception:
        return 500, envelope(request_id, code, "服务内部异常")
    finally:
        logger.info(
            "compare id=%s code=%s model_version=%s elapsed_ms=%.2f",
            canonical_id, code, model_version, (time.perf_counter() - started) * 1000,
        )
