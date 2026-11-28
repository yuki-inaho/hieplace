"""JSON serialization shared by the tool and benchmark."""

import json
from pathlib import Path
import tempfile

import numpy as np


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path: Path, value) -> None:
    content = json.dumps(value, ensure_ascii=False, indent=2, default=_json_value, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(content + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
