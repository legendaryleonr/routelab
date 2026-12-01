"""Runtime settings, read from environment variables with safe defaults."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Configuration for the web service.

    Every field can be overridden with an environment variable named
    ``ROUTELAB_<FIELD_NAME_IN_UPPERCASE>``.
    """

    model_dir: Path = Path("artifacts/model")
    db_path: Path = Path("var/routelab.sqlite3")
    top_k: int = 3

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        defaults = cls()
        return cls(
            model_dir=Path(env.get("ROUTELAB_MODEL_DIR", str(defaults.model_dir))),
            db_path=Path(env.get("ROUTELAB_DB_PATH", str(defaults.db_path))),
            top_k=_int(env, "ROUTELAB_TOP_K", defaults.top_k, minimum=1, maximum=10),
        )


def _int(env: Mapping[str, str], name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {value}")
    return value
