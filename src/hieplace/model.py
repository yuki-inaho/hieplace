"""Small, JSON-compatible domain model and independent geometry checks.

All coordinates and dimensions are in millimetres. Imported body/pad envelopes
are conservative rectangles. Quarter turns are relative to the imported pose.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np


def load_json(path: str | Path) -> dict:
    """Load a board and validate its interchange contract."""
    board = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_board(board)
    return board


def validate_board(board: dict) -> None:
    """Reject malformed geometry/connectivity rather than silently repairing it."""
    if board.get("schema_version") != 1:
        raise ValueError("unsupported board schema_version")
    if not board.get("components"):
        raise ValueError("at least one component is required")
    for key in ("width", "height"):
        if not np.isfinite(board[key]) or board[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    refs = set()
    for comp in board["components"]:
        if comp["ref"] in refs:
            raise ValueError("component references must be unique")
        refs.add(comp["ref"])
        if comp["side"] not in ("front", "back"):
            raise ValueError("side must be front or back")
        if comp["rotation"] not in (0, 1, 2, 3):
            raise ValueError("rotation must be a quarter turn")
        if not all(np.isfinite(comp[k]) for k in ("x", "y", "width", "height")):
            raise ValueError("non-finite component geometry")
        if min(comp["width"], comp["height"]) <= 0:
            raise ValueError("component dimensions must be positive")
    for net in board["nets"]:
        if not np.isfinite(net["weight"]) or net["weight"] <= 0:
            raise ValueError("net weight must be positive")
        for i, dx, dy in net["pins"]:
            if not isinstance(i, int) or not 0 <= i < len(refs):
                raise ValueError("invalid net component index")
            if not np.isfinite([dx, dy]).all():
                raise ValueError("non-finite pin offset")
    for obstacle in board.get("obstacles", []):
        if len(obstacle) != 4 or not np.isfinite(obstacle).all() or min(obstacle[2:]) <= 0:
            raise ValueError("invalid rectangular obstacle")


def human_poses(board: dict) -> np.ndarray:
    """Return a copy, preventing the optimizer from editing source placement."""
    return np.array([[c["x"], c["y"], c["rotation"]] for c in board["components"]],
                    dtype=float)


def extents(board: dict, poses: np.ndarray) -> np.ndarray:
    sizes = np.array([[c["width"], c["height"]] for c in board["components"]])
    odd = np.asarray(poses)[:, 2].astype(int) % 2 == 1
    sizes[odd] = sizes[odd, ::-1]
    return sizes


def rotate_offset(dx: float, dy: float, rotation: int) -> tuple[float, float]:
    return ((dx, dy), (-dy, dx), (-dx, -dy), (dy, -dx))[int(rotation) % 4]


def pin_positions(net: dict, poses: np.ndarray) -> np.ndarray:
    return np.array([np.asarray(poses[i, :2]) + rotate_offset(dx, dy, poses[i, 2])
                     for i, dx, dy in net["pins"]])


def weighted_hpwl(board: dict, poses: np.ndarray) -> float:
    """Independent NumPy reference for Eq. (17), including all retained nets."""
    total = 0.
    for net in board["nets"]:
        pins = pin_positions(net, poses)
        if len(pins) > 1:
            total += net["weight"] * float(np.ptp(pins, axis=0).sum())
    return total


def candidate_legal(board: dict, poses: np.ndarray, i: int, placed: list[int],
                    clearance: float, *, sizes: np.ndarray | None = None) -> bool:
    """Check one body against the board, obstacles, and already placed bodies."""
    pose = poses[i]
    comp = board["components"][i]
    wh = np.array([comp["width"], comp["height"]])
    if int(pose[2]) % 2:
        wh = wh[::-1]
    lo, hi = pose[:2] - wh / 2, pose[:2] + wh / 2
    if np.any(lo < clearance - 1e-12) or np.any(
        hi > np.array([board["width"], board["height"]]) - clearance + 1e-12
    ):
        return False
    peers = [j for j in placed if j != i and board["components"][j]["side"] == comp["side"]]
    if peers:
        sizes = extents(board, poses) if sizes is None else sizes
        spacing = np.abs(poses[peers, :2] - pose[:2]) - (sizes[peers] + wh) / 2
        if np.any(np.all(spacing < clearance - 1e-12, axis=1)):
            return False
    for x, y, w, h in board.get("obstacles", []):
        if np.all(np.abs(pose[:2] - (x, y)) - (wh + (w, h)) / 2 < clearance - 1e-12):
            return False
    return True


def is_legal(board: dict, poses: np.ndarray, clearance: float = 0.) -> bool:
    """Independent rectangle legality oracle, including fixed pose invariance."""
    poses = np.asarray(poses)
    if poses.shape != (len(board["components"]), 3) or not np.isfinite(poses).all():
        return False
    if not np.isin(poses[:, 2], [0, 1, 2, 3]).all():
        return False
    sizes = extents(board, poses)
    for i, c in enumerate(board["components"]):
        if c["fixed"] and not np.allclose(poses[i], [c["x"], c["y"], c["rotation"]],
                                           rtol=0., atol=1e-7):
            return False
        if not candidate_legal(board, poses, i, list(range(i)), clearance, sizes=sizes):
            return False
    return True


def make_synthetic() -> dict:
    """Designed reference fixture; deliberately labelled as synthetic, not human PCB data."""
    components = [
        dict(ref="J1", x=4., y=22., width=4., height=12., rotation=0,
             side="front", fixed=True, kind="connector"),
        dict(ref="J2", x=56., y=22., width=4., height=12., rotation=0,
             side="front", fixed=True, kind="connector"),
        dict(ref="U1", x=30., y=22., width=8., height=8., rotation=0,
             side="front", fixed=False, kind="core"),
    ]
    nets = []
    for side in range(4):
        for k in range(6):
            delta = (k - 2.5) * 1.8
            if side == 0:
                xy, pin = (30 + delta, 28.), (delta * .4, 3.8)
            elif side == 1:
                xy, pin = (37., 22 + delta), (3.8, delta * .4)
            elif side == 2:
                xy, pin = (30 + delta, 16.), (delta * .4, -3.8)
            else:
                xy, pin = (23., 22 + delta), (-3.8, delta * .4)
            idx = len(components)
            components.append(dict(ref=f"R{idx - 2}", x=xy[0], y=xy[1],
                                   width=1.6, height=0.9, rotation=0,
                                   side="front", fixed=False, kind="passive"))
            nets.append(dict(name=f"SIGNAL_{side}_{k}", weight=3., priority=True,
                             pins=[[2, *pin], [idx, -.5, 0.]]))
            nets.append(dict(name=f"PORT_{side}_{k}", weight=1., priority=False,
                             pins=[[0 if side in (0, 3) else 1, 0., (k - 2.5) * 1.8],
                                   [idx, .5, 0.]]))
    return dict(schema_version=1, name="synthetic_core_27", width=60., height=44.,
                components=copy.deepcopy(components), nets=nets,
                obstacles=[[5., 5., 6., 6.]],
                source={"type": "synthetic", "description": "Designed reference; not a human PCB",
                        "units": "mm", "license": "MIT"})


def make_synthetic_two_modules() -> dict:
    """A small fixed-budget fixture for testing inter-module relaxation and MILP."""
    bodies = [
        ("J1", "connector", 2, 10, 2, 2),
        ("U1", "core", 10, 10, 4, 3),
        ("U2", "core", 23, 10, 4, 3),
        ("R1", "passive", 8.5, 14, 2.1, 1.2),
        ("R2", "passive", 11.5, 14, 2.1, 1.2),
        ("R3", "passive", 23, 14, 2.1, 1.2),
        ("R4", "passive", 16, 4, 1.6, 0.9),
        ("R5", "passive", 20, 4, 1.6, 0.9),
        ("R6", "passive", 24, 4, 1.6, 0.9),
        ("R7", "passive", 28, 4, 1.6, 0.9),
    ]
    connections = [
        ("P1", 3, [[1, -1.2, 1.4], [3, 0, -0.4]]),
        ("P2", 3, [[1, 1.2, 1.4], [4, 0, -0.4]]),
        ("P3", 3, [[2, 0, 1.4], [5, 0, -0.4]]),
        ("LINK", 1, [[1, 1.8, 0], [2, -1.8, 0]]),
        ("PORT", 1, [[0, 0.8, 0], [6, -0.5, 0]]),
        ("AUX1", 1, [[1, 0.8, -1.4], [7, -0.5, 0]]),
        ("AUX2", 1, [[2, 0, -1.4], [8, -0.5, 0]]),
        ("AUX3", 1, [[2, 1.8, -1.4], [9, -0.5, 0]]),
    ]
    return {
        "schema_version": 1, "name": "synthetic_two_modules", "width": 32, "height": 20,
        "components": [
            {"ref": ref, "kind": kind, "x": x, "y": y, "width": w, "height": h,
             "rotation": 0, "side": "front", "fixed": ref == "J1"}
            for ref, kind, x, y, w, h in bodies
        ],
        "nets": [
            {"name": name, "weight": weight, "priority": weight == 3, "pins": pins}
            for name, weight, pins in connections
        ],
        "obstacles": [[16, 9, 2, 3]],
        "source": {"type": "synthetic", "license": "MIT"},
    }
