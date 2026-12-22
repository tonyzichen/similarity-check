"""All relative paths are resolved from the repository root."""

from dataclasses import dataclass
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def resolve(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


@dataclass(frozen=True)
class Settings:
    run_dir: Path = ROOT / "runs/e5_122"
    database: Path = ROOT / "web/var/idempotency.sqlite3"
    api_token: str = ""
    device: str = "auto"
    max_text_chars: int = 10000
    max_body_bytes: int = 128 * 1024
    max_inflight: int = 8

    def __post_init__(self):
        if not self.api_token.strip():
            raise ValueError("DUPLICATE_API_TOKEN is required")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("DUPLICATE_DEVICE must be auto/cpu/cuda/mps")
        if min(self.max_text_chars, self.max_body_bytes, self.max_inflight) <= 0:
            raise ValueError("Request limits must be positive")

    @classmethod
    def from_env(cls, *, api_token=None):
        return cls(
            run_dir=resolve(os.getenv("DUPLICATE_RUN_DIR", "runs/e5_122")),
            database=resolve(os.getenv("DUPLICATE_DATABASE", "web/var/idempotency.sqlite3")),
            api_token=os.getenv("DUPLICATE_API_TOKEN", "") if api_token is None else api_token,
            device=os.getenv("DUPLICATE_DEVICE", "auto"),
            max_text_chars=int(os.getenv("DUPLICATE_MAX_TEXT_CHARS", "10000")),
            max_body_bytes=int(os.getenv("DUPLICATE_MAX_BODY_BYTES", "131072")),
            max_inflight=int(os.getenv("DUPLICATE_MAX_INFLIGHT", "8")),
        )
