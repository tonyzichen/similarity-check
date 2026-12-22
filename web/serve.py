"""Start with: python3 -m web.serve --token 'your-api-token' --port 8001."""

import argparse

from .config import Settings


def port_number(value):
    try:
        port = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("port must be an integer between 1 and 65535") from None
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def main(argv=None):
    parser = argparse.ArgumentParser(description="启动智卷有方试题重复度 HTTP 服务")
    parser.add_argument("--token", help="Bearer 鉴权密钥；省略时读取 DUPLICATE_API_TOKEN")
    parser.add_argument("--port", type=port_number, default=8000, help="监听端口（默认 8000）")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    args = parser.parse_args(argv)
    try:
        settings = Settings.from_env(api_token=args.token)
    except ValueError as exc:
        parser.error(str(exc))

    import uvicorn
    from .app import create_app

    # Explicitly use one worker, regardless of WEB_CONCURRENCY, to load one model.
    uvicorn.run(create_app(settings), host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
