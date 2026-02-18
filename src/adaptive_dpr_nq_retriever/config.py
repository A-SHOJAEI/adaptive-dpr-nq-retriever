from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Config at {config_path} must be a mapping")
    return config


def ensure_dirs(config: dict[str, Any]) -> None:
    """Create the expected repository directories from config."""
    paths = config.get("paths", {})
    for key in ["raw_data_dir", "processed_data_dir", "artifacts_dir", "checkpoints_dir", "indexes_dir"]:
        p = paths.get(key)
        if p:
            Path(p).mkdir(parents=True, exist_ok=True)
