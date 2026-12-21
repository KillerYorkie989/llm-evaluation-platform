"""Runtime settings. Live provider access is off unless explicitly enabled."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


PROVIDER_KEY_VARS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY")


def load_provider_keys(path: Path | None = None) -> list[str]:
    """Load provider API keys from a local .env file into os.environ.

    Only the three provider key variables are read. The live-mode switch is never read from the
    file, so live execution still requires LLM_EVAL_ENABLE_LIVE in the process environment.
    Existing environment values win. Returns the names loaded, never their values.
    """
    env_path = path or PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return []
    loaded: list[str] = []
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.strip()
        if name not in PROVIDER_KEY_VARS or os.environ.get(name):
            continue
        value = value.strip().strip("\"'")
        if value:
            os.environ[name] = value
            loaded.append(name)
    return loaded


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    database_path: Path
    data_dir: Path
    live_enabled: bool
    default_concurrency: int = 4
    default_timeout_s: float = 30.0
    default_max_retries: int = 2
    default_max_requests: int = 1000
    default_max_cost_usd: float = 1.0

    @classmethod
    def from_env(cls) -> Settings:
        load_provider_keys()
        return cls(
            database_path=Path(os.environ.get("LLM_EVAL_DB", PROJECT_ROOT / "data" / "evals.db")),
            data_dir=Path(os.environ.get("LLM_EVAL_DATA_DIR", PROJECT_ROOT / "data" / "datasets")),
            live_enabled=_env_bool("LLM_EVAL_ENABLE_LIVE", default=False),
        )
