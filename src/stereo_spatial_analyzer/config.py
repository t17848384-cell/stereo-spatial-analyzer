"""Configuration loading and angle wrapping helpers."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Optional

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_CONFIG_PATH = DATA_DIR / "default_config.json"
DEFAULT_PROFILE_PATH = DATA_DIR / "binaural_profile.json"


def wrap_deg(angle: Any) -> Any:
    """Wrap angle(s) in degrees to the principal interval [-180, 180)."""
    return ((angle + 180.0) % 360.0) - 180.0


def load_config(
    path: Optional[Path | str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load analyzer configuration from JSON and optionally merge section overrides."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = json.load(f)
    if overrides:
        cfg = copy.deepcopy(cfg)
        for key, val in overrides.items():
            if isinstance(val, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(val)
            else:
                cfg[key] = val
    return cfg
