"""HTTP application; start with python3 -m web.serve --token <token>."""

from contextlib import asynccontextmanager
import hmac
import json
import logging
import time
from uuid import UUID

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.concurrency import run_in_threadpool

from .config import Settings
from .inference import Predictor
from .service import ComparisonService, ServiceError

logger = logging.getLogger("web.compare")


def json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def response(request_id, status, code, message, data=None):
    headers = {"Cache-Control": "no-store"}
    if status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    if status == 503:
        headers["Retry-After"] = "1"
    return JSONResponse(
        status_code=status, headers=headers,
        content={"id": request_id, "code": code, "message": message, "data": data},
    )


def create_app(settings=None, predictor_factory=Predictor):
    @asynccontextmanager
    async def lifespan(app):
        configured = settings or Settings.from_env()
        predictor = predictor_factory(configured)
        app.state.settings = configured
        app.state.service = ComparisonService(predictor, configured)
        yield

    app = FastAPI(title="智卷有方 · 试题重复度推理", version="1.0.0", lifespan=lifespan)

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return response(None, exc.status_code, "HTTP_ERROR", "请求路径或方法无效")

    @app.exception_handler(Exception)
    async def internal_error(request, exc):
        return response(getattr(request.state, "request_id", None), 500, "INTERNAL_ERROR", "服务内部异常")

    @app.get("/healthz")
    async def health():
        return {"status": "ok", "model_version": app.state.service.predictor.model_version}

    @app.post("/v1/question-pairs/compare", openapi_extra={
        "requestBody": {"required": True, "content": {"application/json": {"schema": {
            "type": "object", "required": ["id", "text_a", "text_b"],
            "additionalProperties": False,
            "properties": {
                "id": {"type": "string", "format": "uuid"},
                "text_a": {"type": "string", "minLength": 1},
                "text_b": {"type": "string", "minLength": 1},
            },
        }}}},
        "parameters": [{"name": "Authorization", "in": "header", "required": True,
                        "schema": {"type": "string"}, "description": "Bearer <DUPLICATE_API_TOKEN>"}],
    })
    async def compare(request: Request):
        started = time.perf_counter()
        configured = app.state.settings
        request_id = None
        code = "INTERNAL_ERROR"
        model_version = app.state.service.predictor.model_version
        try:
            authorization = request.headers.get("authorization", "")
            scheme, _, token = authorization.partition(" ")
            if scheme.lower() != "bearer" or not hmac.compare_digest(
                token.encode(), configured.api_token.encode(),
            ):
                raise ServiceError(401, "UNAUTHORIZED", "缺少或无效的 Bearer 凭据")
            if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
                raise ServiceError(415, "UNSUPPORTED_MEDIA_TYPE", "请求须使用 application/json")
            body = bytearray()
            async for chunk in request.stream():
                body.extend(chunk)
                if len(body) > configured.max_body_bytes:
                    raise ServiceError(413, "PAYLOAD_TOO_LARGE", "请求体超过大小限制")
            try:
                payload = json.loads(body, object_pairs_hook=json_object)
            except (ValueError, UnicodeError):
                raise ServiceError(400, "INVALID_REQUEST", "请求不是有效 JSON") from None
            if isinstance(payload, dict) and isinstance(payload.get("id"), str):
                try:
                    payload["id"].encode("utf-8")
                    request_id = payload["id"]
                except UnicodeError:
                    pass
            request.state.request_id = request_id
            if not isinstance(payload, dict) or request_id is None:
                raise ServiceError(400, "INVALID_REQUEST", "id 必须为 UUID 字符串")
            try:
                # Canonicalize only storage keys, while echoing the caller's ID.
                canonical_id = str(UUID(request_id))
            except ValueError:
                raise ServiceError(400, "INVALID_REQUEST", "id 必须为 UUID 字符串") from None
            if set(payload) - {"id", "text_a", "text_b"}:
                raise ServiceError(400, "INVALID_REQUEST", "请求仅支持 id、text_a 和 text_b 字段")
            for field in ("text_a", "text_b"):
                value = payload.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ServiceError(400, "INVALID_REQUEST", f"{field} 必须为非空字符串")
                if len(value) > configured.max_text_chars:
                    raise ServiceError(413, "PAYLOAD_TOO_LARGE", f"{field} 超过长度限制")
                try:
                    value.encode("utf-8")
                except UnicodeError:
                    raise ServiceError(400, "INVALID_REQUEST", f"{field} 含无效 Unicode 字符") from None
            result = await run_in_threadpool(
                app.state.service.compare, canonical_id, payload["text_a"], payload["text_b"],
            )
            code = "OK"
            model_version = result["model_version"]
            return response(request_id, 200, code, "判重完成", result)
        except ServiceError as exc:
            code = exc.code
            return response(request_id, exc.status, exc.code, exc.message)
        finally:
            # No request body, Authorization, answers, or raw exception messages.
            # Only log a parsed UUID; invalid IDs may themselves contain question text.
            try:
                log_id = str(UUID(request_id)) if request_id else None
            except ValueError:
                log_id = None
            logger.info(
                "compare id=%s code=%s model_version=%s elapsed_ms=%.2f",
                log_id, code, model_version,
                (time.perf_counter() - started) * 1000,
            )

    return app


app = create_app()
