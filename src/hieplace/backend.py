"""Validated boundary for native kernels and a deliberately simple Python oracle.

The rectangle clearance model is identical in both implementations. Pairwise
clearance expands both rectangles by clearance/2; board and obstacle constraints
require the full clearance. The oracle is for independent correctness checks,
not an implicit fallback when the compiled extension is unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral
import sys
from typing import Any, Sequence

_EPS = 1e-9
_METRIC_KEYS = (
    "hpwl",
    "weighted_hpwl",
    "overlap_area",
    "overlap_pairs",
    "boundary_area",
    "boundary_violations",
    "obstacle_area",
    "obstacle_pairs",
)
Pose = tuple[float, float, int]


@dataclass(frozen=True)
class _Input:
    width: float
    height: float
    sizes: list[tuple[float, float]]
    poses: list[Pose]
    sides: list[int]
    nets: list[list[tuple[int, float, float]]]
    weights: list[float]
    obstacles: list[tuple[float, float, float, float]]
    clearance: float
    fixed: list[bool]

    def raw_args(self) -> tuple:
        return (
            self.width,
            self.height,
            self.sizes,
            self.poses,
            self.sides,
            self.nets,
            self.weights,
            self.obstacles,
            self.clearance,
        )


def _finite(value: Any, label: str, *, positive: bool = False) -> float:
    try:
        converted = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if isinstance(value, bool) or not math.isfinite(converted) or (positive and converted <= 0):
        raise ValueError(f"{label} must be {'positive and ' if positive else ''}finite")
    return converted


def _pack(board: dict, poses: Sequence[Sequence[float]], clearance: float) -> _Input:
    try:
        width = _finite(board["width"], "board width", positive=True)
        height = _finite(board["height"], "board height", positive=True)
        gap = _finite(clearance, "clearance")
        if gap < 0:
            raise ValueError("clearance must be nonnegative")
        components = board["components"]
        if len(poses) != len(components):
            raise ValueError("one pose is required for every component")
        sizes, normalized, sides, fixed = [], [], [], []
        for i, (component, pose) in enumerate(zip(components, poses)):
            if len(pose) != 3:
                raise ValueError(f"pose {i} must contain x, y, quarter_turn")
            sizes.append(
                (
                    _finite(component["width"], f"width {i}", positive=True),
                    _finite(component["height"], f"height {i}", positive=True),
                )
            )
            q = _finite(pose[2], f"rotation {i}")
            if q != int(q) or not 0 <= q <= 3:
                raise ValueError(f"rotation {i} must be a quarter turn in 0..3")
            normalized.append((_finite(pose[0], f"x {i}"), _finite(pose[1], f"y {i}"), int(q)))
            side = component.get("side", "front")
            if side not in ("front", "back"):
                raise ValueError(f"side {i} must be front or back")
            sides.append(0 if side == "front" else 1)
            fixed_value = component.get("fixed", False)
            if not isinstance(fixed_value, bool):
                raise ValueError(f"fixed flag {i} must be boolean")
            fixed.append(fixed_value)
        nets, weights = [], []
        for net_i, net in enumerate(board.get("nets", [])):
            weights.append(_finite(net["weight"], f"net weight {net_i}", positive=True))
            pins = []
            for pin in net["pins"]:
                if len(pin) != 3:
                    raise ValueError("a pin must contain component index, dx, dy")
                index = _finite(pin[0], "pin component index")
                if index != int(index) or not 0 <= index < len(components):
                    raise ValueError("pin component index is out of bounds")
                pins.append((int(index), _finite(pin[1], "pin dx"), _finite(pin[2], "pin dy")))
            nets.append(pins)
        obstacles = []
        for obstacle in board.get("obstacles", []):
            if len(obstacle) != 4:
                raise ValueError("an obstacle must contain center x/y and width/height")
            obstacles.append(
                (
                    _finite(obstacle[0], "obstacle x"),
                    _finite(obstacle[1], "obstacle y"),
                    _finite(obstacle[2], "obstacle width", positive=True),
                    _finite(obstacle[3], "obstacle height", positive=True),
                )
            )
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"malformed board or poses: {exc}") from exc
    return _Input(width, height, sizes, normalized, sides, nets, weights, obstacles, gap, fixed)


def _rotate(dx: float, dy: float, q: int) -> tuple[float, float]:
    return ((dx, dy), (-dy, dx), (-dx, -dy), (dy, -dx))[q]


def _box(
    pose: Pose, size: tuple[float, float], expansion: float = 0
) -> tuple[float, float, float, float]:
    x, y, q = pose
    width, height = size if q % 2 == 0 else (size[1], size[0])
    return (
        x - width / 2 - expansion,
        y - height / 2 - expansion,
        x + width / 2 + expansion,
        y + height / 2 + expansion,
    )


def _intersection(a: tuple, b: tuple) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _evaluate_python(data: _Input) -> tuple:
    hpwl = weighted = overlap = boundary = obstacle_area = 0.0
    overlap_pairs = boundary_violations = obstacle_pairs = 0
    for net, weight in zip(data.nets, data.weights):
        if not net:
            continue
        pins = []
        for i, dx, dy in net:
            x, y, q = data.poses[i]
            ox, oy = _rotate(dx, dy, q)
            pins.append((x + ox, y + oy))
        wire = (
            max(p[0] for p in pins)
            - min(p[0] for p in pins)
            + max(p[1] for p in pins)
            - min(p[1] for p in pins)
        )
        hpwl += wire
        weighted += weight * wire
    raw = [_box(p, s) for p, s in zip(data.poses, data.sizes)]
    pair_boxes = [_box(p, s, data.clearance / 2) for p, s in zip(data.poses, data.sizes)]
    for i, a in enumerate(pair_boxes):
        for j in range(i + 1, len(pair_boxes)):
            if data.sides[i] == data.sides[j]:
                area = _intersection(a, pair_boxes[j])
                if area > _EPS:
                    overlap += area
                    overlap_pairs += 1
        board_box = _box(data.poses[i], data.sizes[i], data.clearance)
        area = max(
            0.0,
            (board_box[2] - board_box[0]) * (board_box[3] - board_box[1])
            - _intersection(board_box, (0.0, 0.0, data.width, data.height)),
        )
        if area > _EPS:
            boundary += area
            boundary_violations += 1
        for x, y, w, h in data.obstacles:
            obstacle_box = _box((x, y, 0), (w, h), data.clearance)
            area = _intersection(raw[i], obstacle_box)
            if area > _EPS:
                obstacle_area += area
                obstacle_pairs += 1
    return (
        hpwl,
        weighted,
        overlap,
        overlap_pairs,
        boundary,
        boundary_violations,
        obstacle_area,
        obstacle_pairs,
    )


def _native_module():
    try:
        from . import _native
    except ImportError as exc:
        raise RuntimeError(
            "native backend unavailable; build with `uv sync` or `uv run maturin develop --release` before selecting native"
        ) from exc
    return _native


def evaluate(
    board: dict, poses: Sequence[Sequence[float]], clearance: float = 0.0, backend: str = "native"
) -> dict[str, float | int]:
    """Measure pin HPWL and rectangular geometric violations, with mm/mm² units."""
    if backend not in ("python", "native"):
        raise ValueError(f"unknown backend: {backend}")
    packed = _pack(board, poses, clearance)
    raw = (
        _evaluate_python(packed)
        if backend == "python"
        else _native_module().evaluate_raw(*packed.raw_args())
    )
    return dict(zip(_METRIC_KEYS, raw))


def refine(
    board: dict,
    poses: Sequence[Sequence[float]],
    *,
    clearance: float = 0.2,
    iterations: int = 10000,
    seed: int = 0,
    backend: str = "native",
) -> dict:
    """Polish a feasible placement using a seeded native simulated annealer.

    Fixed components retain their poses at entry. Returned best cost never
    exceeds the starting cost. This local stage is not the paper's MP stage.
    """
    if backend != "native":
        raise ValueError("refine requires the explicit native backend")
    if (
        isinstance(iterations, bool)
        or not isinstance(iterations, Integral)
        or not 0 <= iterations <= sys.maxsize
    ):
        raise ValueError("iterations must be a nonnegative integer")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    packed = _pack(board, poses, clearance)
    attempted = int(iterations) if any(not flag for flag in packed.fixed) else 0
    output, trace, accepted = _native_module().refine_raw(
        *packed.raw_args(), packed.fixed, attempted, int(seed)
    )
    return {"poses": output, "trace": trace, "attempted": attempted, "accepted": accepted}
