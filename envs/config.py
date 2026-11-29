"""Loads configs/default.yaml. All constants come from here, never from the code."""
import copy
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def load_config(path=None, overrides=None):
    """Return the config dict. `overrides` is a nested dict merged on top (used by tests)."""
    with open(path or DEFAULT_PATH) as f:
        cfg = yaml.safe_load(f)
    if overrides:
        _merge(cfg, overrides)
    return copy.deepcopy(cfg)


def _merge(base, extra):
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
