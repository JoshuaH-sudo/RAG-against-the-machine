"""Small helpers for making folders and reading and writing JSON files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def ensure_directory(path: Path) -> None:
    """Make the folder, and any missing parent folders, if it isn't there yet."""

    path.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Any:
    """Read a JSON file and return what's in it."""

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: Path, payload: Any) -> None:
    """Write data to a JSON file, making its folder first if needed."""

    ensure_directory(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
