# 智卷有方重复度 REST 与 MCP 服务

实现《10.国赛技术优化方案》§2.2 的单题对比较。Embedding 召回、权限题池、业务开关和失败降级由智卷有方处理。仓库未提供难度模型或难度接口。MCP 仅提供单题对工具，批量查重继续走智卷有方原有的 REST 调用链。

## 安装和启动

以下命令在仓库根目录执行，建议 Python 3.12。MCP 使用官方 Python SDK `mcp==2.4.0`，要求 Python 3.11 或更新版本（与 `difficulty-classification` 保持一致）。先按设备安装 PyTorch（CUDA 使用对应官方 wheel），再用启动服务的同一个 `python3` 安装依赖。

```bash
python3 -m pip install -r web/requirements.txt
python3 -m web.serve --token 'your-api-token' --port 8001
```

macOS 使用 Homebrew 的 Python 时，可把依赖装到当前账号的用户包目录，随后直接用同一条启动命令。

```bash
python3 -m pip install --user --break-system-packages -r web/requirements.txt
```

若启动时出现 `ModuleNotFoundError: No module named 'mcp'`，用 `python3 -m pip show mcp` 检查当前解释器能否找到 SDK。

Linux 无 GPU 的服务器使用固定 CPU 构建的依赖入口，确保安装依赖与启动服务使用同一个 Python：

```bash
python3 -m pip install --upgrade pip
python3 -m pip install --no-cache-dir -r web/requirements-cpu.txt
python3 -c "import torch; print(torch.__version__)"
```

Python 3.9/3.10 环境继续提供 REST 和健康检查。启用 MCP 时需使用 Python 3.11+ 安装依赖并启动服务。上述 PyTorch 2.7.1 Linux x86_64 CPU wheel 要求 glibc 2.28 或更新。若安装提示找不到匹配版本，先检查 `python3 --version`、`uname -m` 和 `ldd --version`。

若服务器尚未同步 `requirements-cpu.txt`，可以先执行 `python3 -m pip install --no-cache-dir 'torch==2.7.1+cpu' --index-url https://download.pytorch.org/whl/cpu`，成功后再安装 `web/requirements.txt`。CPU 构建满足其 `torch>=2.7` 要求；不要加 `--upgrade` 升级整套依赖，否则可能重新选择通用构建。CPU 部署后续更新也应使用 `requirements-cpu.txt`。

若下载或安装时仅显示 `Killed`，说明进程被系统终止，需检查 `free -h` 和内核日志（例如 `dmesg -T | tail -n 30`），确认是否为 OOM。禁用 pip 缓存可减少缓存占用，但不保证解决内存不足，也不会降低模型运行所需的内存。

`--token` 优先于环境变量 `DUPLICATE_API_TOKEN`；也可省略 `--token`，沿用环境变量配置。`--port` 默认 8000，`--host` 默认 `127.0.0.1`；需要其他机器直连时可添加 `--host 0.0.0.0`。启动入口固定使用一个 worker，无需传 workers，不受 `WEB_CONCURRENCY` 影响。可用 `python3 -m web.serve --help` 查看参数。

不自动加载 `.env`，其余配置由 shell、进程管理器或部署平台注入。Token 为空时启动失败。模型在启动时加载一次，不调用训练代码、不联网下载，加载失败时不会启动可用的服务。原有 `python3 -m uvicorn web.app:app --port 8001 --workers 1` 启动方式仍可使用，须通过环境变量配置 Token。

同机器联调地址为 `http://127.0.0.1:8001`。其他机器访问时，在内网配置监听地址/反向代理；正式接入按契约通过反向代理提供 HTTPS，配置服务端证书和访问控制。代理请求体限制建议与服务保持一致，调用方超时应包含排队和推理时间。此仓库不包含生产域名、证书或智卷有方 Spring Boot 端的配置修改。

## REST 调用

```bash
curl http://127.0.0.1:8001/healthz

curl -X POST http://127.0.0.1:8001/v1/question-pairs/compare \
  -H 'Authorization: Bearer your-api-token' \
  -H 'Content-Type: application/json' \
  -d '{"id":"3c539a98-49c4-4c31-a94e-721f0a6ed8f2","text_a":"什么是机会成本？","text_b":"机会成本的含义是什么？"}'
```

成功响应（分数、版本以真实推理结果为准）：

```json
{
  "id": "3c539a98-49c4-4c31-a94e-721f0a6ed8f2",
  "code": "OK",
  "message": "判重完成",
  "data": {
    "is_duplicate": true,
    "duplicate_score": 0.91,
    "threshold": 0.06388290971517563,
    "model_version": "duplicate-e5_122-<artifact-sha256-prefix>"
  }
}
```

`id` 必须是调用方生成的 UUID 字符串，响应原样回传。题干必须为非空字符串，不接受其他字段。判定使用 `duplicate_score >= threshold`。分数取二分类 softmax 的正类（标签 1），不是文字重合百分比或经校准的真实概率。不会套用文档示例中的 0.72 阈值。

失败统一返回 `{"id": "可读取的请求id或null", "code": "错误码", "message": "说明", "data": null}`。鉴权、媒体类型、超限等在解析正文前拒绝的请求返回 `id: null`。

| HTTP | code | 含义 |
| --- | --- | --- |
| 200 | OK | 真实有效判定或首次成功结果的重放 |
| 400 | INVALID_REQUEST | JSON/UUID/字段无效、空题干、未知或重复字段 |
| 401 | UNAUTHORIZED | 缺少或错误 Bearer Token |
| 409 | IDEMPOTENCY_KEY_REUSED | 相同 UUID 对应不同题干（包含空白、顺序变化） |
| 413 | PAYLOAD_TOO_LARGE | 正文或单题干超限 |
| 415 | UNSUPPORTED_MEDIA_TYPE | 未使用 application/json |
| 503 | SERVICE_BUSY | 在途推理请求已满，可有界重试 |
| 503 | STORAGE_UNAVAILABLE | 幂等数据库暂不可用，可有界重试 |
| 503 | INFERENCE_FAILED | 推理失败或分数非法，可有界重试 |
| 500 | INTERNAL_ERROR | 未预期异常 |

所有判重响应禁止 HTTP 缓存；503 附带 `Retry-After: 1`。Spring Boot 每次调用传入 Bearer 请求头，核对响应 ID、`code`、布尔判定及模型版本。重试沿用原 UUID 和原题干；失败不能按成功的非重复结果使用或长期缓存。`GET /healthz` 无需凭据，模型加载完成后返回 `status` 和 `model_version`。交互文档为 `/docs`，OpenAPI 为 `/openapi.json`。

## MCP 调用

服务使用同一进程和启动命令。设置 `DUPLICATE_API_TOKEN` 后运行 `python3 -m web.serve --port 8001`，本机 MCP 地址为 `http://127.0.0.1:8001/mcp`。使用 Streamable HTTP，支持 `2025-11-25`。每个请求都要带 `Authorization: Bearer …`，包括初始化通知和工具列表。服务端调用请省略 `Origin`。MCP 使用无状态传输，无需保存 `Mcp-Session-Id`。反向代理应保留 `/mcp` 路径并转发 `Authorization`、`Accept` 和 `MCP-Protocol-Version`。

下面使用环境变量中的凭据和示例题干。初始化后使用返回的 `result.protocolVersion` 作为后续请求的协议版本。

```bash
mcp_url=http://127.0.0.1:8001/mcp
mcp_post() {
  curl -sS "$mcp_url" \
    -H "Authorization: Bearer ${DUPLICATE_API_TOKEN:?请先配置测试凭据}" \
    -H 'Content-Type: application/json' \
    -H 'Accept: application/json, text/event-stream' \
    "$@"
}

mcp_post --data '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"example","version":"1.0"}}}'
# 此处假定 initialize 返回的 result.protocolVersion 为 2025-11-25。
version_header='MCP-Protocol-Version: 2025-11-25'
mcp_post -H "$version_header" --data '{"jsonrpc":"2.0","method":"notifications/initialized"}'
mcp_post -H "$version_header" --data '{"jsonrpc":"2.0","id":2,"method":"tools/list"}'
mcp_post -H "$version_header" --data '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"compare_question_pair","arguments":{"id":"3c539a98-49c4-4c31-a94e-721f0a6ed8f2","text_a":"什么是机会成本？","text_b":"机会成本的含义是什么？"}}}'
```

`notifications/initialized` 返回 HTTP 202，`tools/list` 返回唯一工具 `compare_question_pair`。工具成功时，`result.structuredContent` 和 REST 响应使用相同字段，`result.content` 同时提供文本形式的 JSON。下例省略文本副本，分数和模型版本仅为示例。

```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "result": {
    "isError": false,
    "structuredContent": {
      "id": "3c539a98-49c4-4c31-a94e-721f0a6ed8f2",
      "code": "OK",
      "message": "判重完成",
      "data": {
        "is_duplicate": true,
        "duplicate_score": 0.91,
        "threshold": 0.06388290971517563,
        "model_version": "duplicate-e5_122-<artifact-sha256-prefix>"
      }
    }
  }
}
```

调用失败时检查 `result.isError` 和 `result.structuredContent.code`。工具错误通常以 HTTP 200 返回，`data` 为 `null`。沿用上表错误码，例如同一 UUID 对应不同题干时返回 `IDEMPOTENCY_KEY_REUSED`，未知工具返回 `UNKNOWN_TOOL`。缺少或无效凭据在 HTTP 层返回 401，HTTP 正文超限返回 413，格式错误的 JSON-RPC 消息使用协议错误。重试可在 REST 和 MCP 之间切换，须沿用原 UUID 和原题干。

### Java MCP SDK 0.18.3

Maven 坐标为 `io.modelcontextprotocol.sdk:mcp:0.18.3`。用服务根地址构造传输，指定 `/mcp`，并通过请求构建器为每次请求设置同一 Bearer 凭据。下例在 JDK 17+ 中执行。

```java
import io.modelcontextprotocol.client.McpClient;
import io.modelcontextprotocol.client.transport.HttpClientStreamableHttpTransport;
import io.modelcontextprotocol.spec.McpSchema.CallToolRequest;
import java.time.Duration;
import java.util.Map;
import java.util.UUID;

var transport = HttpClientStreamableHttpTransport.builder("http://127.0.0.1:8001")
    .endpoint("/mcp")
    .customizeRequest(request -> request.header(
        "Authorization", "Bearer " + System.getenv("DUPLICATE_API_TOKEN")))
    .build();
try (var client = McpClient.sync(transport).requestTimeout(Duration.ofSeconds(30)).build()) {
    var protocolVersion = client.initialize().protocolVersion();
    var tools = client.listTools().tools();
    var call = client.callTool(new CallToolRequest("compare_question_pair", Map.of(
        "id", UUID.randomUUID().toString(),
        "text_a", "什么是机会成本？",
        "text_b", "机会成本的含义是什么？")));
    var result = (Map<?, ?>) call.structuredContent();
    if (Boolean.TRUE.equals(call.isError())) {
        throw new IllegalStateException(String.valueOf(result.get("code")));
    }
}
```

## 模型与配置

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| DUPLICATE_API_TOKEN | 无，必填 | 服务间共享 Bearer 凭据 |
| DUPLICATE_RUN_DIR | runs/e5_122 | 包含 best/、config.json、best_threshold.json 的训练目录 |
| DUPLICATE_DATABASE | web/var/idempotency.sqlite3 | 幂等持久化文件 |
| DUPLICATE_DEVICE | auto | auto 按 CUDA → MPS → CPU 选择；也可固定 cpu/cuda/mps |
| DUPLICATE_MAX_TEXT_CHARS | 10000 | 单题干字符上限 |
| DUPLICATE_MAX_BODY_BYTES | 131072 | 正文字节上限 |
| DUPLICATE_MAX_INFLIGHT | 8 | 服务层在途推理数量上限（包括等候模型锁的请求） |

相对路径均从仓库根目录解析，绝对路径也支持。当前普通损失实验的实际阈值为 `0.06388290971517563`，最大 token 长度为 256，均从训练产物读取；题对超出 token 长度时按训练使用的 tokenizer `truncation=True` 截断。部署时复制训练目录中的 `best/`、`config.json` 和 `best_threshold.json` 即可，无需 checkpoint 或测试数据。不同实验通过 `DUPLICATE_RUN_DIR` 显式切换，不自动选择最新目录。

版本由权重、模型配置、tokenizer、阈值及最大长度的摘要生成；替换产物后重启，应用侧应按新版本重新计算相关缓存。不要在进程加载期间修改模型文件。

SQLite 保存 UUID、题干组合的 SHA-256 摘要与成功结果，不保存题干正文。成功结果在重启、切换模型后仍按同一 UUID 返回首次结果（版本可能是旧版本）；新一轮比较须生成新 UUID。推理失败不保存判定，但保留 ID 与题干的绑定，原请求可以重试。并发相同 UUID 只计算一次，冲突返回 409。模型推理串行保护，等候数量有上限；调用方需使用连接复用、有界并发与有限次数重试。客户端超时不会中断已开始的推理，重试仍沿用原 ID。

幂等数据库须部署在可写的持久化本地卷并保留备份，不应放在临时容器层或网络文件系统；记录不自动过期。不要在业务重试窗口内清空数据库，否则会丢失首次结果语义。多实例应使用独立设计的共享幂等存储，本实现以单进程单实例为部署基线。

应用日志仅记录 UUID、结果码、模型版本和耗时，不记录凭据、题干或原始模型请求。成功响应和日志均使用实际判定版本，重放时使用首次判定版本；失败日志使用当前加载版本。

## 验证

```bash
python -m unittest discover -s web/tests -v
python -m unittest discover -s tests -v
```

接口测试使用可控预测器，覆盖 REST 契约和 MCP 初始化、工具发现、鉴权、输入上限、结果一致性及并发上限。跨协议测试验证先 REST 后 MCP 使用同一 UUID 和题干时只推理一次，以及同一 UUID 变更题干时返回冲突。

本次使用 Python 3.12.16 和 MCP Python SDK 2.4.0 完成验证。原有 Web 测试 17 项、新增 MCP 测试 8 项、模型实验测试 21 项均通过。以 CPU 启动实际模型服务后，使用 Java MCP SDK 0.18.3（JDK 17）协商到 `2025-11-25`，通过工具列表、MCP 推理、REST 结果重放一致性、同 ID 冲突和无凭据 HTTP 401 检查。另用 Python 3.9.6 和测试预测器验证了 REST 判重、鉴权和健康检查。
