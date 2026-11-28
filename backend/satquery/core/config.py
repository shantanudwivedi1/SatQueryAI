"""Application settings, read from environment variables with safe defaults.

SATQUERY_REGISTRY      path to the model registry file (default: configs/registry.toml)
SATQUERY_ALLOW_MOCKS   "1"/"true" to allow mock models (default: off)
"""

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]  # core -> satquery -> backend -> repo


@dataclass(frozen=True)
class Settings:
    registry_path: Path
    allow_mocks: bool


def get_settings() -> Settings:
    return Settings(
        registry_path=Path(
            os.environ.get("SATQUERY_REGISTRY", REPO_ROOT / "configs" / "registry.toml")
        ),
        allow_mocks=os.environ.get("SATQUERY_ALLOW_MOCKS", "").lower() in {"1", "true", "yes"},
    )
