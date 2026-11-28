"""Hierarchical initialization, circle relaxation, HPWL MILP, and alignment.

This is an independently specified HiePlace-inspired implementation. It uses
HiGHS, explicit reproducible approximations, and a separately labelled Rust
local refinement stage; it is not the authors' C++/Gurobi implementation.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp, minimize
from scipy.sparse import coo_matrix

from .backend import refine
from .connectivity import priority_crossings
from .model import (candidate_legal, extents, human_poses, is_legal, pin_positions,
                    rotate_offset, validate_board, weighted_hpwl)


def knapsack_select(sizes: list[int], values: list[float], capacity: int) -> list[int]:
    """Exact 0/1 DP with reverse traceback; discretization is the caller's policy."""
    if len(sizes) != len(values) or capacity < 0 or any(w <= 0 for w in sizes):
        raise ValueError("invalid knapsack sizes, values, or capacity")
    if not np.isfinite(values).all():
        raise ValueError("knapsack values must be finite")
    dp = np.zeros((len(sizes) + 1, capacity + 1))
    for i, (size, value) in enumerate(zip(sizes, values), 1):
        dp[i] = dp[i - 1]
        if size <= capacity:
            dp[i, size:] = np.maximum(dp[i - 1, size:], dp[i - 1, :-size] + value)
    selected, left = [], capacity
    for i in range(len(sizes), 0, -1):
        if dp[i, left] > dp[i - 1, left] + 1e-12:
            selected.append(i - 1)
            left -= sizes[i - 1]
    return list(reversed(selected))


def random_legal(board: dict, seed: int = 0, clearance: float = 0.,
                 retries: int = 10) -> np.ndarray:
    """Seeded random sequential packing without using movable human coordinates."""
    validate_board(board)
    if clearance < 0 or not np.isfinite(clearance):
        raise ValueError("clearance must be finite and nonnegative")
    rng = np.random.default_rng(seed)
    source = human_poses(board)
    fixed = [i for i, c in enumerate(board["components"]) if c["fixed"]]
    for k, i in enumerate(fixed):
        if not candidate_legal(board, source, i, fixed[:k], clearance):
            raise ValueError(f"infeasible fixed component: {board['components'][i]['ref']}")
    movable = [i for i, c in enumerate(board["components"]) if not c["fixed"]]
    sizes = np.array([[c["width"], c["height"]] for c in board["components"]])
    for _ in range(retries):
        poses, placed = source.copy(), fixed.copy()
        # Large-first packing avoids making the final large body impossible.
        order = sorted(movable, key=lambda i: -np.prod(sizes[i]) * rng.uniform(.9, 1.1))
        for i in order:
            found = False
            for _ in range(2000):
                q = int(rng.integers(4))
                wh = sizes[i] if q % 2 == 0 else sizes[i, ::-1]
                lower = wh / 2 + clearance + 1e-6
                upper = np.array([board["width"], board["height"]]) - lower
                if np.any(upper < lower):
                    continue
                poses[i] = (*rng.uniform(lower, upper), q)
                if candidate_legal(board, poses, i, placed, clearance):
                    found = True
                    placed.append(i)
                    break
            if not found:
                break
        else:
            return poses
    raise ValueError("random packing found no feasible placement within declared retry budget")


def component_groups(board: dict, max_members: int = 4) -> list[list[int]]:
    """Connected, same-size/same-side noncore components; power-net cliques avoided."""
    comps = board["components"]
    adjacency = [set() for _ in comps]
    for net in board["nets"]:
        members = sorted({int(pin[0]) for pin in net["pins"]})
        if len(members) > 8:
            continue
        for i in members:
            adjacency[i].update(j for j in members if j != i)
    unused = {i for i, c in enumerate(comps) if not c["fixed"] and c["kind"] != "core"}
    groups = []
    while unused:
        i = min(unused)
        unused.remove(i)
        group = [i]
        for j in sorted(adjacency[i] & unused):
            if (comps[j]["side"] == comps[i]["side"]
                    and abs(comps[i]["width"] - comps[j]["width"]) < .05
                    and abs(comps[i]["height"] - comps[j]["height"]) < .05):
                group.append(j)
                unused.remove(j)
                if len(group) >= max_members:
                    break
        groups.append(group)
    return groups


def _modules(board: dict) -> tuple[list[int], np.ndarray]:
    comps = board["components"]
    cores = [i for i, c in enumerate(comps) if c["kind"] == "core"]
    if not cores:
        movable = [i for i, c in enumerate(comps) if not c["fixed"]]
        if not movable:
            return [], np.zeros(len(comps), dtype=int)
        cores = [max(movable, key=lambda i: comps[i]["width"] * comps[i]["height"])]
    cores = sorted(cores, key=lambda i: -comps[i]["width"] * comps[i]["height"])[:6]
    adjacency = [set() for _ in comps]
    for net in board["nets"]:
        ids = {int(pin[0]) for pin in net["pins"]}
        if len(ids) <= 8:
            for i in ids:
                adjacency[i].update(ids - {i})
    distances = np.full((len(cores), len(comps)), len(comps) + 1)
    for k, core in enumerate(cores):
        distances[k, core] = 0
        queue = [core]
        for i in queue:
            for j in adjacency[i]:
                if distances[k, j] > distances[k, i] + 1:
                    distances[k, j] = distances[k, i] + 1
                    queue.append(j)
    return cores, distances.argmin(axis=0)


def relaxed_module_centers(initial: np.ndarray, radii: np.ndarray, weights: np.ndarray,
                           width: float, height: float, seed: int = 0, *,
                           fixed_modules: set[int] | None = None) -> tuple[np.ndarray, dict]:
    """Dimensionless Eq. (13) variant; singularities regularized explicitly.

    The original equation mixes length powers. We normalize by board diagonal
    and declare repulsion_scale=1.0 instead of assuming mil coefficients work in mm.
    """
    initial = np.asarray(initial, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if not len(radii):
        return initial.copy(), {"success": True, "iterations": 0, "message": "no modules"}
    scale = math.hypot(width, height)
    r = np.minimum(radii / scale, min(width, height) / (2 * scale) * .95)
    fixed_modules = fixed_modules or set()
    bounds = [(initial[i, j] / scale,) * 2 if i in fixed_modules
              else (r[i], size / scale - r[i])
              for i in range(len(r)) for j, size in enumerate((width, height))]
    rng = np.random.default_rng(seed)
    x0 = initial / scale + rng.normal(0, .002, initial.shape)
    x0 = np.clip(x0.ravel(), [b[0] for b in bounds], [b[1] for b in bounds])

    def objective(x):
        xy = x.reshape(-1, 2)
        loss = 0.
        for i in range(len(r)):
            for j in range(i + 1, len(r)):
                distance2 = max(float(np.sum((xy[i] - xy[j]) ** 2)), 1e-8)
                target = float((r[i] + r[j]) ** 2)
                repulsion = target / distance2 - 1.
                strength = max(float((r[i] * r[j]) ** 2), 0.001) if distance2 <= target else 1.
                loss += weights[i, j] * distance2 + strength * repulsion
        # A tiny centering term resolves an otherwise translation-free optimum.
        loss += 1e-4 * float(np.sum((xy - [width / (2 * scale), height / (2 * scale)]) ** 2))
        return loss

    result = minimize(objective, x0, method="SLSQP", bounds=bounds,
                      options={"maxiter": 150, "ftol": 1e-9})
    success = bool(result.success) and np.isfinite(result.x).all() and np.isfinite(result.fun)
    selected = result.x if success else x0
    xy = selected.reshape(-1, 2) * scale
    return xy, {"success": bool(success), "iterations": int(getattr(result, "nit", 0)),
                "message": str(result.message), "objective": float(objective(selected)),
                "dimensionless": True, "repulsion_scale": 1.0}


def _net_targets(board: dict, poses: np.ndarray, i: int, placed: set[int]) -> list[tuple]:
    targets = []
    for net in board["nets"]:
        own = [p for p in net["pins"] if p[0] == i]
        other = [p for p in net["pins"] if p[0] in placed and p[0] != i]
        if own and other:
            points = np.array([poses[j, :2] + rotate_offset(dx, dy, poses[j, 2])
                               for j, dx, dy in other])
            targets.append((net["weight"], points.min(axis=0), points.max(axis=0), own))
    return targets


def _place_near(board: dict, poses: np.ndarray, i: int, placed: list[int],
                target: np.ndarray, clearance: float, *, allow_rotation: bool = True) -> bool:
    """Find a feasible candidate by vectorized grid and neighbor-edge enumeration."""
    comp = board["components"][i]
    wh0 = np.array([comp["width"], comp["height"]])
    sizes = extents(board, poses)
    peers = [j for j in placed if board["components"][j]["side"] == comp["side"]]
    targets = _net_targets(board, poses, i, set(placed))
    best = None
    margin = clearance + 1e-5
    # The whole grid is a proposal set; the final positions are continuous MILP outputs.
    step = max(.35, min(board["width"], board["height"]) / 90.)
    for q in (range(4) if allow_rotation else [0]):
        wh = wh0 if q % 2 == 0 else wh0[::-1]
        lo = wh / 2 + margin
        hi = np.array([board["width"], board["height"]]) - lo
        if np.any(hi < lo):
            continue
        xs = np.arange(lo[0], hi[0] + step * .1, step)
        ys = np.arange(lo[1], hi[1] + step * .1, step)
        xs = np.unique(np.clip(np.r_[xs, target[0]], lo[0], hi[0]))
        ys = np.unique(np.clip(np.r_[ys, target[1]], lo[1], hi[1]))
        grid = np.array(np.meshgrid(xs, ys)).reshape(2, -1).T
        valid = np.ones(len(grid), dtype=bool)
        for j in peers:
            separation = (sizes[j] + wh) / 2 + margin
            valid &= ~np.all(np.abs(grid - poses[j, :2]) < separation, axis=1)
        for x, y, w, h in board.get("obstacles", []):
            valid &= ~np.all(np.abs(grid - [x, y]) < (wh + [w, h]) / 2 + margin, axis=1)
        grid = grid[valid]
        if not len(grid):
            continue
        costs = .03 * np.abs(grid - target).sum(axis=1)
        for weight, lower, upper, own in targets:
            offsets = np.array([rotate_offset(dx, dy, q) for _, dx, dy in own])
            low = np.minimum(grid + offsets.min(axis=0), lower)
            high = np.maximum(grid + offsets.max(axis=0), upper)
            costs += weight * (high - low).sum(axis=1)
        k = int(costs.argmin())
        if best is None or costs[k] < best[0]:
            best = (float(costs[k]), grid[k, 0], grid[k, 1], q)
    if best is None:
        return False
    poses[i] = best[1:]
    return True


def _priority_target(core_xy, core_size, comp, side, tangent, clearance, extra_depth=0.):
    normal_axis = 1 - side % 2
    depth = comp["height" if normal_axis else "width"]
    offset = np.empty(2)
    offset[normal_axis] = (1 if side < 2 else -1) * (
        core_size[normal_axis] / 2 + clearance + depth / 2 + extra_depth)
    offset[1 - normal_axis] = tangent
    return core_xy + offset


def _priority_value(poses, nets, index, target, span, perimeter):
    trial = poses.copy()
    trial[index] = (*target, 0)
    hpwl = sum(float(np.ptp(pin_positions(net, trial), axis=0).sum()) for net in nets)
    return span * (1 - hpwl / perimeter)


def hierarchical_seed(board: dict, initial: np.ndarray, clearance: float, seed: int) -> tuple:
    """Place cores, perimeter-priority rows, then connected same-size groups."""
    comps = board["components"]
    poses = np.asarray(initial).copy()
    cores, module_ids = _modules(board)
    groups = component_groups(board)
    fixed = [i for i, c in enumerate(comps) if c["fixed"]]
    centers = np.array([initial[core, :2] if core in fixed else
                        np.mean(initial[np.flatnonzero(module_ids == k), :2], axis=0)
                        for k, core in enumerate(cores)])
    radii = np.array([.55 * math.sqrt(sum(c["width"] * c["height"]
                                        for i, c in enumerate(comps) if module_ids[i] == k))
                      for k in range(len(cores))])
    weights = np.zeros((len(cores), len(cores)))
    for net in board["nets"]:
        mids = sorted({int(module_ids[p[0]]) for p in net["pins"]})
        for a in mids:
            for b in mids:
                if a != b:
                    weights[a, b] += net["weight"]
    centers, relaxation = relaxed_module_centers(
        centers, radii, weights, board["width"], board["height"], seed,
        fixed_modules={k for k, core in enumerate(cores) if core in fixed},
    )
    placed = fixed.copy()
    protected = set(fixed + cores)
    cohesive, priority_pairs, dp_records = [], [], []
    rows = {}
    for k, core in enumerate(cores):
        if core in fixed:
            continue
        if not _place_near(board, poses, core, placed, centers[k], clearance, allow_rotation=False):
            raise ValueError("hierarchical core packing failed")
        placed.append(core)
    for k, core in enumerate(cores):
        cw, ch = extents(board, poses)[core]
        attachments = {}
        priority_nets = {}
        for net in board["nets"]:
            if not net.get("priority"):
                continue
            corepins = [p for p in net["pins"] if p[0] == core]
            if not corepins:
                continue
            anchor = np.mean([rotate_offset(*p[1:], poses[core, 2]) for p in corepins], axis=0)
            for i in sorted({p[0] for p in net["pins"]}):
                if (i not in protected and i not in placed and module_ids[i] == k
                        and comps[i]["side"] == comps[core]["side"]):
                    attachments.setdefault(i, []).append(anchor)
                    priority_nets.setdefault(i, []).append({
                        **net, "pins": [p for p in net["pins"] if p[0] in (core, i)],
                    })
        sides = {s: [] for s in range(4)}
        for i, pins in attachments.items():
            dx, dy = np.mean(pins, axis=0)
            if abs(dx / cw) >= abs(dy / ch):
                side = 1 if dx >= 0 else 3
                tangent = dy
            else:
                side = 0 if dy >= 0 else 2
                tangent = dx
            sides[side].append((i, float(tangent)))
        for side, items in sides.items():
            items.sort(key=lambda item: (item[1], item[0]))
            length = ch if side % 2 else cw
            # Side-specific 0.1 mm discretization avoids overfilling the physical perimeter.
            gap = clearance + 1e-5
            spans = [comps[i]["height" if side % 2 else "width"] + gap for i, _ in items]
            values = [_priority_value(
                poses, priority_nets[i], i,
                _priority_target(poses[core, :2], (cw, ch), comps[i], side,
                                 np.clip(tangent, -(length - span) / 2, (length - span) / 2)
                                 if span <= length else 0., gap),
                span, 2 * (cw + ch),
            ) for span, (i, tangent) in zip(spans, items)]
            chosen = set(knapsack_select([max(1, math.ceil(x * 10)) for x in spans],
                                         values, max(0, math.floor(length * 10))))
            record = {"core": comps[core]["ref"], "side": side, "candidates": len(items),
                      "first_row": len(chosen), "first_row_realized": 0, "deferred": 0}
            dp_records.append(record)
            first_depth = max((comps[items[j][0]]["width" if side % 2 else "height"] + gap
                               for j in chosen), default=0.)
            for row in (0, 1):
                row_items = [(j, pair) for j, pair in enumerate(items) if (j in chosen) == (row == 0)]
                cursor = -sum(spans[j] for j, _ in row_items) / 2
                for j, (i, _) in row_items:
                    tangential = cursor + spans[j] / 2
                    cursor += spans[j]
                    target = _priority_target(poses[core, :2], (cw, ch), comps[i], side,
                                              tangential, gap, row * first_depth)
                    poses[i] = (*target, 0)
                    if candidate_legal(board, poses, i, placed, clearance):
                        placed.append(i)
                        protected.add(i)
                        priority_pairs.append((core, i))
                        rows[i] = (core, side, row)
                        record["first_row_realized"] += int(row == 0)
                    else:
                        record["deferred"] += 1
    # Place groups as row/column patterns; split only when no pattern is feasible.
    for group in sorted(groups, key=lambda g: -sum(comps[i]["width"] * comps[i]["height"] for i in g)):
        group = [i for i in group if i not in placed]
        if not group:
            continue
        i = group[0]
        target = poses[cores[int(module_ids[i])], :2] if cores else np.array([board["width"] / 2, board["height"] / 2])
        if not _place_near(board, poses, i, placed, target, clearance):
            raise ValueError("hierarchical standard component packing failed")
        placed.append(i)
        for j in group[1:]:
            wh = extents(board, poses)[i]
            success = False
            for delta in ([wh[0] + clearance + 1e-5, 0.], [0., wh[1] + clearance + 1e-5],
                          [-wh[0] - clearance - 1e-5, 0.], [0., -wh[1] - clearance - 1e-5]):
                poses[j] = (* (poses[i, :2] + delta), poses[i, 2])
                if candidate_legal(board, poses, j, placed, clearance):
                    placed.append(j)
                    cohesive.append((i, j))
                    protected.update((i, j))
                    success = True
                    break
            if not success:
                if not _place_near(board, poses, j, placed, target, clearance):
                    raise ValueError("split group packing failed")
                placed.append(j)
    # Nonpassive leftovers may not belong to a group (e.g. additional core-like ICs).
    for i in range(len(comps)):
        if i not in placed:
            if not _place_near(board, poses, i, placed,
                               np.array([board["width"] / 2, board["height"] / 2]), clearance):
                raise ValueError("remaining component packing failed")
            placed.append(i)
    poses, ordering = reorder_priority(board, poses, list(rows), clearance, rows=rows)
    return poses, {"cores": cores, "module_ids": module_ids.tolist(),
                   "module_centers": centers.tolist(), "module_radii": radii.tolist(),
                   "groups": groups, "cohesive": cohesive,
                   "priority_pairs": priority_pairs, "protected": sorted(protected),
                   "dp": dp_records, "reordering": ordering, "relaxation": relaxation}


def reorder_priority(board: dict, initial: np.ndarray, indices: list[int],
                     clearance: float = 0., max_passes: int = 3, *,
                     rows: dict | None = None) -> tuple[np.ndarray, dict]:
    """Algorithm-1-style swaps ranked by (crossings, HPWL), including zero crossings.

    Apply to the realized DP placement, since heterogeneous public footprints do
    not admit the paper's unspecified 1D ParseData mapping. Only equal-envelope,
    same-side movable parts swap sites; every move is independently legalized.
    """
    poses = initial.copy()
    sizes = extents(board, poses)
    candidates = sorted(set(i for i in indices if not board["components"][i]["fixed"]))
    before = priority_crossings(board, poses)
    score = (before, weighted_hpwl(board, poses))
    accepted = 0
    for _ in range(max_passes):
        changed = False
        for index, i in enumerate(candidates):
            for j in candidates[index + 1:]:
                if ((rows is not None and rows[i] != rows[j])
                        or board["components"][i]["side"] != board["components"][j]["side"]
                        or not np.allclose(sizes[i], sizes[j], rtol=0, atol=1e-9)):
                    continue
                old = poses[[i, j]].copy()
                poses[[i, j], :2] = poses[[j, i], :2]
                if not (candidate_legal(board, poses, i, list(range(len(poses))), clearance)
                        and candidate_legal(board, poses, j, list(range(len(poses))), clearance)):
                    poses[[i, j]] = old
                    continue
                crossings = priority_crossings(board, poses)
                candidate = (crossings, weighted_hpwl(board, poses))
                if candidate < score:
                    score = candidate
                    accepted += 1
                    changed = True
                else:
                    poses[[i, j]] = old
        if not changed:
            break
    return poses, {"crossings_before": before, "crossings_after": score[0],
                   "accepted_swaps": accepted, "max_passes": max_passes,
                   "score": "lexicographic (projected crossings, weighted HPWL)"}


@dataclass
class _LinearModel:
    lower: list = field(default_factory=list)
    upper: list = field(default_factory=list)
    integer: list = field(default_factory=list)
    cost: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    cols: list = field(default_factory=list)
    vals: list = field(default_factory=list)
    row_lower: list = field(default_factory=list)
    row_upper: list = field(default_factory=list)

    def var(self, lower=-np.inf, upper=np.inf, cost=0., integer=0):
        idx = len(self.cost)
        self.lower.append(lower)
        self.upper.append(upper)
        self.cost.append(cost)
        self.integer.append(integer)
        return idx

    def add(self, coefficients: dict, lower=-np.inf, upper=np.inf):
        row = len(self.row_lower)
        for col, value in coefficients.items():
            if value:
                self.rows.append(row)
                self.cols.append(col)
                self.vals.append(value)
        self.row_lower.append(lower)
        self.row_upper.append(upper)

    def solve(self, seconds, relative_gap):
        matrix = coo_matrix((self.vals, (self.rows, self.cols)),
                            shape=(len(self.row_lower), len(self.cost))).tocsc()
        return milp(np.array(self.cost), integrality=np.array(self.integer),
                    bounds=Bounds(self.lower, self.upper),
                    constraints=LinearConstraint(matrix, self.row_lower, self.row_upper),
                    options={"time_limit": float(seconds), "mip_rel_gap": float(relative_gap), "presolve": True})


@dataclass
class _ModuleLimits:
    regions: list[tuple[np.ndarray, np.ndarray]]
    module_ids: list[int]
    core_bounds: dict[int, tuple[np.ndarray, np.ndarray]]

    def contains(self, board, poses, clearance) -> bool:
        sizes = extents(board, poses)
        for i, component in enumerate(board["components"]):
            if component["fixed"]:
                continue
            low, high = self.regions[self.module_ids[i]]
            padding = sizes[i] / 2 + clearance
            if (np.any(poses[i, :2] - padding < low - 1e-7)
                    or np.any(poses[i, :2] + padding > high + 1e-7)):
                return False
        return all(np.all((low - 1e-7 <= poses[i, :2]) & (poses[i, :2] <= high + 1e-7))
                   for i, (low, high) in self.core_bounds.items())


def _module_limits(board, poses, hierarchy, clearance, core_travel):
    """Bound MP by relaxed regions enlarged just enough to include the legal seed."""
    cores = hierarchy.get("cores", [])
    if len(cores) < 2:
        return None
    extent = np.array([board["width"], board["height"]])
    sizes = extents(board, poses)
    module_ids = hierarchy["module_ids"]
    regions, core_bounds = [], {}
    for k, (core, xy, radius) in enumerate(zip(cores, hierarchy["module_centers"],
                                              hierarchy["module_radii"])):
        xy = np.asarray(xy)
        members = [i for i, mod in enumerate(module_ids) if mod == k and not board["components"][i]["fixed"]]
        lower, upper = xy - radius, xy + radius
        if members:
            padding = sizes[members] / 2 + clearance + 1e-5
            lower = np.minimum(lower, (poses[members, :2] - padding).min(axis=0))
            upper = np.maximum(upper, (poses[members, :2] + padding).max(axis=0))
        regions.append((np.maximum(lower, 0), np.minimum(upper, extent)))
        if not board["components"][core]["fixed"]:
            core_bounds[core] = (
                np.maximum(np.minimum(xy - core_travel, poses[core, :2]), 0),
                np.minimum(np.maximum(xy + core_travel, poses[core, :2]), extent),
            )
    return _ModuleLimits(regions, module_ids, core_bounds)


def solve_hpwl(board: dict, initial: np.ndarray, *, clearance: float = 0.,
               time_limit: float = 5., reduced: bool = True, max_free_pairs: int = 24,
               relative_gap: float = .01,
               cohesion: list[tuple[int, int]] | None = None,
               protected: list[int] | None = None, module_limits: _ModuleLimits | None = None) -> dict:
    """Pin-accurate HPWL MILP with selectable 0/90° rotations and nonoverlap.

    Reduced mode fixes separating directions inherited from a feasible hierarchy
    except for the nearest max_free_pairs. This is more restrictive than the
    paper's intermodule-only relation fixing, an explicit scalability tradeoff.
    """
    start = time.perf_counter()
    initial = np.asarray(initial, dtype=float)
    n = len(board["components"])
    comps = board["components"]
    protected = set(protected or [])
    cohesion = cohesion or []
    for i, j in cohesion:
        protected.update((i, j))
    sizes = extents(board, initial)
    model = _LinearModel()
    xy, rot = [], []
    board_extent = np.array([board["width"], board["height"]])
    for i, comp in enumerate(comps):
        if comp["fixed"]:
            xy.append([model.var(initial[i, k], initial[i, k]) for k in range(2)])
            rot.append(None)
        else:
            bounds = module_limits.core_bounds.get(i) if module_limits is not None else None
            lo, hi = bounds if bounds is not None else (np.zeros(2), board_extent)
            xy.append([model.var(lo[k], hi[k]) for k in range(2)])
            rot.append(None if i in protected else model.var(0., 1., integer=1))
    for i in range(n):
        margin = clearance + (0. if comps[i]["fixed"] else 1e-5)
        if module_limits is not None and not comps[i]["fixed"]:
            lower, upper = module_limits.regions[module_limits.module_ids[i]]
        else:
            lower, upper = np.zeros(2), board_extent
        for axis in range(2):
            half = sizes[i, axis] / 2
            delta = (sizes[i, 1-axis] - sizes[i, axis]) / 2
            low = {xy[i][axis]: 1.}
            high = {xy[i][axis]: 1.}
            if rot[i] is not None:
                low[rot[i]] = -delta
                high[rot[i]] = delta
            model.add(low, lower=lower[axis] + half + margin)
            model.add(high, upper=upper[axis] - half - margin)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)
             if comps[i]["side"] == comps[j]["side"]
             and not (comps[i]["fixed"] and comps[j]["fixed"])]
    free = set()
    if reduced:
        closeness = sorted(pairs, key=lambda ij: np.sum(
            np.abs(initial[ij[0], :2] - initial[ij[1], :2]) /
            ((sizes[ij[0]] + sizes[ij[1]]) / 2 + .1)))
        free = set(closeness[:max_free_pairs])
    fixed_relations = 0

    def separation(i, j, direction, switch=None, obstacle=None):
        axis, sign = direction // 2, 1. if direction % 2 == 0 else -1.
        wh_j = sizes[j] if j is not None else np.asarray(obstacle[2:])
        coeff = {xy[i][axis]: sign}
        rhs = -(sizes[i, axis] + wh_j[axis]) / 2 - clearance - 1e-5
        if j is not None:
            coeff[xy[j][axis]] = -sign
        else:
            rhs += sign * obstacle[axis]
        if rot[i] is not None:
            coeff[rot[i]] = (sizes[i, 1-axis] - sizes[i, axis]) / 2
        if j is not None and rot[j] is not None:
            coeff[rot[j]] = (sizes[j, 1-axis] - sizes[j, axis]) / 2
        if switch is not None:
            # Board variables and all rotated extents are already bounded.
            big_m = 3 * board_extent[axis] + clearance
            if obstacle is not None:
                big_m += abs(obstacle[axis]) + wh_j[axis] / 2
            coeff[switch] = big_m
            rhs += big_m
        model.add(coeff, upper=rhs)

    for i, j in pairs:
        if reduced and (i, j) not in free:
            separation_gaps = np.abs(initial[i, :2] - initial[j, :2]) - (sizes[i] + sizes[j]) / 2
            axis = int(separation_gaps.argmax())
            direction = axis * 2 + int(initial[i, axis] > initial[j, axis])
            separation(i, j, direction)
            fixed_relations += 1
        else:
            switches = [model.var(0., 1., integer=1) for _ in range(4)]
            model.add(dict.fromkeys(switches, 1.), lower=1.)
            for direction, switch in enumerate(switches):
                separation(i, j, direction, switch)
    for i, comp in enumerate(comps):
        if comp["fixed"]:
            continue
        for obstacle in board.get("obstacles", []):
            switches = [model.var(0., 1., integer=1) for _ in range(4)]
            model.add(dict.fromkeys(switches, 1.), lower=1.)
            for direction, switch in enumerate(switches):
                separation(i, None, direction, switch, obstacle)
    for i, j in cohesion:
        for axis in range(2):
            offset = initial[i, axis] - initial[j, axis]
            model.add({xy[i][axis]: 1., xy[j][axis]: -1.}, lower=offset, upper=offset)
    for net in board["nets"]:
        if len(net["pins"]) < 2:
            continue
        lower = [model.var(cost=-net["weight"]) for _ in range(2)]
        upper = [model.var(cost=net["weight"]) for _ in range(2)]
        for i, dx, dy in net["pins"]:
            off = rotate_offset(dx, dy, initial[i, 2])
            next_off = rotate_offset(dx, dy, (int(initial[i, 2]) + 1) % 4)
            for axis in range(2):
                low = {lower[axis]: 1., xy[i][axis]: -1.}
                high = {xy[i][axis]: 1., upper[axis]: -1.}
                if rot[i] is not None:
                    low[rot[i]] = -(next_off[axis] - off[axis])
                    high[rot[i]] = next_off[axis] - off[axis]
                model.add(low, upper=off[axis])
                model.add(high, upper=-off[axis])
    result = model.solve(time_limit, relative_gap)
    answer = dict(success=False, poses=initial.copy(), objective=weighted_hpwl(board, initial),
                  status=int(result.status), message=str(result.message),
                  runtime_s=time.perf_counter() - start, variables=len(model.cost),
                  binary_variables=int(sum(model.integer)), constraints=len(model.row_lower),
                  fixed_relations=fixed_relations, reduced=reduced,
                  module_regions=len(module_limits.regions) if module_limits is not None else 0,
                  bounded_cores=len(module_limits.core_bounds) if module_limits is not None else 0,
                  mip_gap=float(result.mip_gap) if getattr(result, "mip_gap", None) is not None else None)
    if result.x is not None:
        poses = initial.copy()
        for i in range(n):
            poses[i, :2] = result.x[xy[i]]
            if rot[i] is not None:
                poses[i, 2] = (int(initial[i, 2]) + int(round(result.x[rot[i]]))) % 4
            if comps[i]["fixed"]:
                poses[i] = initial[i]
        if is_legal(board, poses, clearance) and (
                module_limits is None or module_limits.contains(board, poses, clearance)):
            answer.update(success=True, poses=poses, objective=weighted_hpwl(board, poses))
        else:
            answer["message"] += "; rejected by independent geometry oracle"
    return answer


def alignment_count(board: dict, poses: np.ndarray, cell_size: float = 8.,
                    tolerance: float = .15) -> int:
    """Explicit grid-local equal-size pair proxy; not the paper's unpublished MC settings."""
    sizes = extents(board, poses)
    count = 0
    for i, a in enumerate(board["components"]):
        if a["kind"] != "passive":
            continue
        for j in range(i + 1, len(poses)):
            b = board["components"][j]
            if b["kind"] != "passive" or a["side"] != b["side"]:
                continue
            if not np.allclose(sizes[i], sizes[j], atol=.05, rtol=0):
                continue
            if np.array_equal(np.floor(poses[i, :2] / cell_size), np.floor(poses[j, :2] / cell_size)):
                count += int(np.all(np.abs(poses[i, :2] - poses[j, :2]) > tolerance))
    return count


def align_components(board: dict, initial: np.ndarray, clearance: float,
                     protected: list[int] | None = None, *, cell_size: float = 8.,
                     tolerance: float = .15, cost_allowance: float = 1.01) -> tuple[np.ndarray, dict]:
    """Greedy alignment with geometric rollback and a 1% total cost allowance."""
    poses = initial.copy()
    protected = set(protected or [])
    start_cost = weighted_hpwl(board, poses)
    before = alignment_count(board, poses, cell_size, tolerance)
    accepted = 0
    sizes = extents(board, poses)
    current_count = before
    cells = np.floor(poses[:, :2] / cell_size)
    for i, comp in enumerate(board["components"]):
        if comp["fixed"] or i in protected or comp["kind"] != "passive":
            continue
        peers = [j for j, other in enumerate(board["components"]) if i != j
                 and other["side"] == comp["side"]
                 and other["kind"] == "passive"
                 and np.allclose(sizes[i], sizes[j], atol=.05, rtol=0)
                 and np.array_equal(cells[i], cells[j])]
        original = poses[i].copy()
        committed = False
        for j in peers:
            for axis in (0, 1):
                poses[i] = original
                poses[i, axis] = poses[j, axis]
                if candidate_legal(board, poses, i, list(range(len(poses))), clearance):
                    new_count = alignment_count(board, poses, cell_size, tolerance)
                    if new_count < current_count and weighted_hpwl(board, poses) <= start_cost * cost_allowance:
                        current_count = new_count
                        accepted += 1
                        committed = True
                        break
            if committed:
                break
        if not committed:
            poses[i] = original
    return poses, {"before": before, "after": alignment_count(board, poses, cell_size, tolerance),
                   "accepted": accepted, "hpwl_budget_ratio": cost_allowance}


def optimize(board: dict, initial: np.ndarray, *, seed: int = 0, clearance: float = 0.,
             time_limit: float = 5., iterations: int = 20000,
             free_pair_limit: int = 24, relative_gap: float = .01,
             alignment_cell: float = 8., alignment_tolerance: float = .15,
             alignment_allowance: float = 1.01, module_core_travel_mm: float = 2.,
             compare_milp: bool = False) -> dict:
    """Run all stages; final cost stays below the initial cost, with alignment slack."""
    validate_board(board)
    if not math.isfinite(module_core_travel_mm) or module_core_travel_mm < 0:
        raise ValueError("module core travel must be finite and nonnegative")
    if not is_legal(board, initial, clearance):
        raise ValueError("optimizer requires a feasible initial placement")
    started = time.perf_counter()
    initial = np.asarray(initial, dtype=float)
    before = weighted_hpwl(board, initial)
    stages, timings = {}, {}
    t = time.perf_counter()
    try:
        poses, hierarchy = hierarchical_seed(board, initial, clearance, seed)
        stages["grouping"] = {"groups": len(hierarchy["groups"]),
                              "cohesive_pairs": len(hierarchy["cohesive"]), "success": True}
        stages["priority_dp"] = hierarchy["dp"]
        stages["priority_reordering"] = hierarchy["reordering"]
        stages["relaxation"] = hierarchy["relaxation"]
    except ValueError as exc:
        poses, hierarchy = initial.copy(), {"protected": [], "cohesive": [], "priority_pairs": []}
        stages.update(grouping={"success": False, "message": str(exc)},
                      priority_dp={"success": False}, relaxation={"success": False})
    timings["hierarchy_s"] = time.perf_counter() - t
    stage_costs = [("random", before), ("hierarchy", weighted_hpwl(board, poses))]
    t = time.perf_counter()
    mp_seed = poses
    limits = _module_limits(board, poses, hierarchy, clearance, module_core_travel_mm)
    mp_options = dict(clearance=clearance, cohesion=hierarchy["cohesive"] + hierarchy["priority_pairs"],
                      protected=hierarchy["protected"], max_free_pairs=free_pair_limit,
                      relative_gap=relative_gap, module_limits=limits)
    mp = reduced = solve_hpwl(board, mp_seed, time_limit=time_limit, **mp_options)
    remaining = time_limit - (time.perf_counter() - t)
    if not mp["success"] and remaining > 0 and (limits is not None or hierarchy["cohesive"]):
        relaxed_options = {**mp_options, "module_limits": None, "cohesion": hierarchy["priority_pairs"]}
        mp = solve_hpwl(board, mp_seed, time_limit=remaining, **relaxed_options)
        stages["mp_recovery"] = {"first_status": reduced["status"], "first_message": reduced["message"],
                                 "released": "module regions and group cohesion"}
    timings["mp_s"] = time.perf_counter() - t
    stages["mp"] = {k: v for k, v in mp.items() if k != "poses"}
    if limits is not None:
        stages["module_limits"] = {
            "regions": limits.regions, "core_bounds": {
                board["components"][i]["ref"]: bounds for i, bounds in limits.core_bounds.items()},
            "module_ids": limits.module_ids, "core_travel_mm": module_core_travel_mm,
        }
    if mp["success"] and mp["objective"] < weighted_hpwl(board, poses):
        poses = mp["poses"]
    stage_costs.append(("mp", weighted_hpwl(board, poses)))
    mp_poses = poses.copy()
    # Explicit additional stage: native local refinement is a separate ablation.
    if weighted_hpwl(board, poses) > before:
        poses = initial.copy()
        stages["retained_random_before_polish"] = True
    t = time.perf_counter()
    polish_board = copy.deepcopy(board)
    for i in hierarchy["protected"]:
        polish_board["components"][i]["fixed"] = True
    polish = refine(polish_board, poses, clearance=clearance, iterations=iterations, seed=seed)
    poses = np.asarray(polish["poses"])
    timings["refinement_s"] = time.perf_counter() - t
    stages["refinement"] = {k: v for k, v in polish.items() if k != "poses"}
    stages["refinement"]["temporarily_fixed_refs"] = [board["components"][i]["ref"]
                                                      for i in hierarchy["protected"]]
    stage_costs.append(("native_refinement", weighted_hpwl(board, poses)))
    t = time.perf_counter()
    aligned, alignment = align_components(board, poses, clearance, hierarchy["protected"],
                                          cell_size=alignment_cell, tolerance=alignment_tolerance,
                                          cost_allowance=alignment_allowance)
    if weighted_hpwl(board, aligned) <= before + 1e-6:
        poses = aligned
    else:
        alignment["rejected_for_initial_cost"] = True
    stages["alignment"] = alignment
    timings["alignment_s"] = time.perf_counter() - t
    stage_costs.append(("alignment", weighted_hpwl(board, poses)))
    if not is_legal(board, poses, clearance):
        raise RuntimeError("internal error: final placement failed independent legality check")
    runtime = time.perf_counter() - started
    if compare_milp and limits is not None:
        full = solve_hpwl(board, mp_seed, reduced=False, time_limit=time_limit, **mp_options)
        stages["mp_ablation"] = {
            name: {k: v for k, v in result.items() if k != "poses"}
            for name, result in (("reduced", reduced), ("full", full))
        }
    return {"poses": poses, "cost_before": before, "cost_after": weighted_hpwl(board, poses),
            "runtime_s": runtime, "stages": stages,
            "timings": timings, "stage_costs": stage_costs, "seed": seed,
            "mp_poses": mp_poses}
