"""HTTP application; start with python3 -m web.serve --token <token>."""

from contextlib import asynccontextmanager
import sys

from fastapi import FastAPI, Request
from starlette.exceptions import HTTPException

from .config import Settings
from .contract import PAIR_INPUT_SCHEMA, compare_payload, envelope, read_json, require_token, rest_response
from .inference import Predictor
from .service import ComparisonService, ServiceError

# MCP SDK 2.4 requires Python 3.11+. Keep legacy REST deployments working.
MCP_AVAILABLE = sys.version_info >= (3, 11)
if MCP_AVAILABLE:
    from .mcp_api import create_session_manager, mount_mcp


def create_app(settings=None, predictor_factory=Predictor):
    @asynccontextmanager
    async def lifespan(app):
        configured = settings or Settings.from_env()
        predictor = predictor_factory(configured)
        app.state.settings = configured
        app.state.service = ComparisonService(predictor, configured)
        if MCP_AVAILABLE:
            app.state.mcp = create_session_manager(app.state.service, configured)
            async with app.state.mcp.run():
                yield
        else:
            yield

    app = FastAPI(title="智卷有方 · 试题重复度推理", version="1.0.0", lifespan=lifespan)
    if MCP_AVAILABLE:
        mount_mcp(app)

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return rest_response(exc.status_code, envelope(None, "HTTP_ERROR", "请求路径或方法无效"))

    @app.exception_handler(Exception)
    async def internal_error(request, exc):
        return rest_response(500, envelope(None, "INTERNAL_ERROR", "服务内部异常"))

    @app.get("/healthz")
    async def health():
        return {"status": "ok", "model_version": app.state.service.predictor.model_version}

    @app.post("/v1/question-pairs/compare", openapi_extra={
        "requestBody": {"required": True, "content": {"application/json": {"schema": PAIR_INPUT_SCHEMA}}},
        "parameters": [{"name": "Authorization", "in": "header", "required": True,
                        "schema": {"type": "string"}, "description": "Bearer <DUPLICATE_API_TOKEN>"}],
    })
    async def compare(request: Request):
        configured = app.state.settings
        try:
            require_token(request.headers, configured.api_token)
            payload, _ = await read_json(request, configured.max_body_bytes)
        except ServiceError as exc:
            return rest_response(exc.status, envelope(None, exc.code, exc.message))
        status, result = await compare_payload(app.state.service, configured, payload, echo_invalid_id=True)
        return rest_response(status, result)

    return app


app = create_app()
