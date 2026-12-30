"""Load project settings, with an optional machine-local override."""

import json
from pathlib import Path

BASE = Path(__file__).resolve().parent


def load_config():
    local = BASE / "config.local.json"
    path = local if local.exists() else BASE / "config.json"
    return json.loads(path.read_text(encoding="utf-8"))


def configure_runtime():
    packages = load_config().get("runtime_packages")
    if packages:
        path = (BASE / packages).resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Runtime packages not found: {path}")
        return str(path)
    return None
