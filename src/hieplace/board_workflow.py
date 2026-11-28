"""Single-board workflow for installed tools and Python callers."""

import json
import math
from pathlib import Path
import sys

from ._json import write_json
from .kicad import load_board
from .kicad_export import export_board
from .model import human_poses, is_legal, load_json, validate_board
from .placement import optimize, random_legal


def _prevent_input_overwrite(source: Path, output: Path) -> None:
    if source.resolve() == output.resolve() or (output.exists() and source.samefile(output)):
        raise ValueError("output must differ from the input file")


def place_board(
    source: Path,
    output: Path,
    *,
    seed: int = 0,
    initial: str = "random",
    clearance: float = 0.0,
    time_limit: float = 5.0,
    iterations: int = 20000,
) -> dict:
    """Optimize one board and save poses with the normalized input they refer to."""
    if not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if not math.isfinite(clearance) or clearance < 0:
        raise ValueError("clearance must be finite and nonnegative")
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time limit must be finite and positive")
    if not 0 <= iterations <= sys.maxsize:
        raise ValueError("iterations must be a nonnegative integer")
    if initial not in ("random", "source"):
        raise ValueError("initial must be random or source")

    _prevent_input_overwrite(source, output)
    try:
        if source.suffix.lower() == ".kicad_pcb":
            board = load_board(source)
        elif source.suffix.lower() == ".json":
            board = load_json(source)
        else:
            raise ValueError("input must be a .kicad_pcb or normalized .json board")
        if board.get("source", {}).get("outline_model") == "bounding-box-only":
            raise ValueError("Re-import the source PCB to check its actual Edge.Cuts before placement")
        poses = human_poses(board) if initial == "source" else random_legal(board, seed, clearance)
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError(f"invalid board in {source}: {exc}") from exc

    result = optimize(board, poses, seed=seed, clearance=clearance,
                      time_limit=time_limit, iterations=iterations)
    summary = {
        "seed": seed,
        "initial": initial,
        "clearance_mm": clearance,
        "milp_time_limit_s": time_limit,
        "iterations": iterations,
        "cost_before": result["cost_before"],
        "cost_after": result["cost_after"],
        "runtime_s": result["runtime_s"],
    }
    write_json(output, {
        "schema_version": 1,
        "board": board,
        "poses": result["poses"],
        **summary,
    })
    return {"output": str(output), "board": board.get("name", source.stem), **summary}


def export_placement(placement: Path, source: Path, output: Path, pcbnew_python: str) -> dict:
    """Apply the saved poses to their original KiCad PCB."""
    _prevent_input_overwrite(placement, output)
    saved = json.loads(placement.read_text(encoding="utf-8"))
    if not isinstance(saved, dict) or saved.get("schema_version") != 1:
        raise ValueError("expected placement JSON from hieplace place")
    try:
        board, poses = saved["board"], saved["poses"]
        validate_board(board)
        clearance = float(saved.get("clearance_mm", 0.))
        if not math.isfinite(clearance) or clearance < 0 or not is_legal(board, poses, clearance):
            raise ValueError("Placement violates the saved board geometry or fixed poses")
        return export_board(board, poses, source, output, pcbnew_python)
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError(f"invalid placement in {placement}: {exc}") from exc
