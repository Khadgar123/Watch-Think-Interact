"""Portable project paths resolved from environment variables."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def env_path(name: str, default: str | Path) -> Path:
    value = os.environ.get(name)
    path = Path(value).expanduser() if value else Path(default).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


WORKSPACE_ROOT = env_path("THINKSTREAM_WORKSPACE_ROOT", PROJECT_ROOT.parent)
DATA_ROOT = env_path("THINKSTREAM_DATA_ROOT", PROJECT_ROOT / "data" / "agent_v5")
BENCHMARK_ROOT = env_path("THINKSTREAM_BENCHMARK_ROOT", WORKSPACE_ROOT / "data")
MODEL_ROOT = env_path("THINKSTREAM_MODEL_ROOT", WORKSPACE_ROOT / "models")
ENV_ROOT = env_path("THINKSTREAM_ENV_ROOT", WORKSPACE_ROOT / "envs")
CUDA_ENV = env_path("THINKSTREAM_CUDA_ENV", ENV_ROOT / "thinkstream")
OUTPUT_ROOT = env_path("THINKSTREAM_OUTPUT_ROOT", PROJECT_ROOT / "output")
RUNTIME_ROOT = env_path("THINKSTREAM_RUNTIME_ROOT", PROJECT_ROOT / ".runtime")
