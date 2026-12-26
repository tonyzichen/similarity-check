"""MCP Streamable HTTP adapter for the FastAPI process."""

import json
import logging

from mcp import types
from mcp.server import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp_types.version import SUPPORTED_PROTOCOL_VERSIONS
from pydantic import TypeAdapter
from starlette.datastructures import MutableHeaders
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import Message, Receive, Scope, Send

from .contract import PAIR_INPUT_SCHEMA, compare_payload, envelope, read_json, require_token, rest_response
from .service import ServiceError

TOOL_NAME = "compare_question_pair"

# The SDK's low-level transport logs at DEBUG and can include raw request bodies
# or validation diagnostics. All untrusted input is checked before it reaches the SDK.
logging.getLogger("mcp").setLevel(logging.INFO)

MESSAGE_ADAPTER = TypeAdapter(types.JSONRPCMessage)
CLIENT_REQUEST_ADAPTER = TypeAdapter(types.ClientRequest)
CLIENT_NOTIFICATION_ADAPTER = TypeAdapter(types.ClientNotification)


def make_tool_result(status, result):
    return types.CallToolResult(
        is_error=status != 200,
        structured_content=result,
        content=[types.TextContent(type="text", text=json.dumps(result, ensure_ascii=False))],
    )


def create_session_manager(service, settings):
    async def list_tools(_ctx, _params):
        return types.ListToolsResult(tools=[types.Tool(
            name=TOOL_NAME,
            description="比较两道题干并返回重复度分数和判定。",
            input_schema=PAIR_INPUT_SCHEMA,
        )])

    # Use the REST validator so both protocols have the same validation,
    # error codes and input limits. SDK schema errors can echo input values.
    async def call_tool(_ctx, params):
        if params.name == TOOL_NAME:
            status, result = await compare_payload(service, settings, params.arguments)
        else:
            status, result = 404, envelope(None, "UNKNOWN_TOOL", "工具不存在")
        return make_tool_result(status, result)

    server = Server("question-similarity", version="1.0.0", on_list_tools=list_tools, on_call_tool=call_tool)
    return StreamableHTTPSessionManager(
        app=server, stateless=True, json_response=True, max_request_body_size=settings.max_body_bytes,
    )


def rpc_error(code, message, request_id=None):
    return JSONResponse(
        {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}},
        status_code=400,
        headers={"Cache-Control": "no-store"},
    )


def has_surrogate(value):
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeError:
            return True
        return False
    if isinstance(value, dict):
        return any(has_surrogate(key) or has_surrogate(item) for key, item in value.items())
    if isinstance(value, list):
        return any(has_surrogate(item) for item in value)
    return False


def tool_result_response(request_id, status, result):
    return JSONResponse(
        {"jsonrpc": "2.0", "id": request_id,
         "result": make_tool_result(status, result).model_dump(by_alias=True, mode="json", exclude_none=True)},
        headers={"Cache-Control": "no-store"},
    )


def check_message(payload):
    # Check the SDK's wire types before handing over the body. Its validation
    # diagnostics can otherwise include parts of the original request.
    try:
        message = MESSAGE_ADAPTER.validate_python(payload)
    except (ValueError, RecursionError):
        return rpc_error(types.INVALID_REQUEST, "Invalid JSON-RPC message")
    if not isinstance(message, (types.JSONRPCRequest, types.JSONRPCNotification)):
        # This service does not initiate JSON-RPC requests to clients.
        return rpc_error(types.INVALID_REQUEST, "Unexpected JSON-RPC response")
    request_id = message.id if isinstance(message, types.JSONRPCRequest) else None
    if isinstance(request_id, str):
        try:
            request_id.encode("utf-8")
        except UnicodeError:
            return rpc_error(types.INVALID_REQUEST, "Invalid JSON-RPC id")
    try:
        values = message.model_dump(by_alias=True, mode="json", exclude_none=True)
        if isinstance(message, types.JSONRPCRequest):
            CLIENT_REQUEST_ADAPTER.validate_python(values)
        else:
            CLIENT_NOTIFICATION_ADAPTER.validate_python(values)
    except (ValueError, RecursionError):
        return rpc_error(types.INVALID_PARAMS, "Invalid request parameters", request_id)
    return None


class McpEndpoint:
    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        request = Request(scope, receive)
        settings = request.app.state.settings
        try:
            require_token(request.headers, settings.api_token)
            # This is a server-to-server endpoint. Reject browser origins
            # without restricting the Host used by existing reverse proxies.
            if "origin" in request.headers:
                raise ServiceError(403, "INVALID_ORIGIN", "MCP 不允许浏览器来源")
        except ServiceError as exc:
            await rest_response(exc.status, envelope(None, exc.code, exc.message))(scope, receive, send)
            return

        protocol_version = request.headers.get("mcp-protocol-version")
        if protocol_version is not None and protocol_version not in SUPPORTED_PROTOCOL_VERSIONS:
            await rpc_error(types.INVALID_REQUEST, "Unsupported MCP protocol version")(scope, receive, send)
            return

        receive_body = receive
        if request.method == "POST":
            try:
                payload, body = await read_json(request, settings.max_body_bytes)
            except ServiceError as exc:
                response = (
                    rpc_error(types.PARSE_ERROR, "Invalid JSON")
                    if exc.status == 400 else rest_response(exc.status, envelope(None, exc.code, exc.message))
                )
                await response(scope, receive, send)
                return
            error = check_message(payload)
            if error is not None:
                await error(scope, receive, send)
                return
            if has_surrogate(payload):
                # The SDK's strict JSON parser rejects lone surrogates before the
                # tool handler runs. Answer tool calls with the shared REST
                # validator so both protocols return the same error envelope.
                if payload.get("method") == "tools/call":
                    arguments = payload.get("params", {}).get("arguments")
                    status, result = await compare_payload(request.app.state.service, settings, arguments)
                    await tool_result_response(payload.get("id"), status, result)(scope, receive, send)
                else:
                    await rpc_error(types.PARSE_ERROR, "Invalid JSON")(scope, receive, send)
                return

            async def replay_body():
                nonlocal body
                if body is not None:
                    message = {"type": "http.request", "body": body, "more_body": False}
                    body = None
                    return message
                return await receive()

            receive_body = replay_body

        async def send_response(message: Message):
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).setdefault("Cache-Control", "no-store")
            await send(message)

        await request.app.state.mcp.handle_request(scope, receive_body, send_response)


def mount_mcp(app):
    # ASGI endpoints let the SDK handle method negotiation after authentication.
    # Register the exact URL so Java clients can POST without a slash redirect.
    endpoint = McpEndpoint()
    app.router.routes.extend([Route("/mcp", endpoint), Route("/mcp/", endpoint)])
