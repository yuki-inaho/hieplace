"""Measurement definitions, kept separate from the placement objective."""

from __future__ import annotations

import numpy as np

from .backend import evaluate
from .connectivity import priority_crossings
from .model import extents, human_poses, is_legal, pin_positions
from .placement import alignment_count


def measure(board: dict, poses: np.ndarray, clearance: float = 0., *,
            alignment_cell: float = 8., alignment_tolerance: float = .15) -> dict:
    poses = np.asarray(poses)
    metrics = evaluate(board, poses, clearance)
    sizes = extents(board, poses)
    priority_hpwl = 0.
    for net in board["nets"]:
        if net.get("priority") and len(net["pins"]) > 1:
            priority_hpwl += float(np.ptp(pin_positions(net, poses), axis=0).sum())
    fixed = [i for i, c in enumerate(board["components"]) if c["fixed"]]
    displacement = float(np.max(np.abs(poses[fixed] - human_poses(board)[fixed]))) if fixed else 0.
    metrics.update(
        priority_hpwl=priority_hpwl,
        priority_crossings_2d=priority_crossings(board, poses),
        misaligned_pairs_grid=alignment_count(board, poses, alignment_cell, alignment_tolerance),
        fixed_max_displacement=displacement,
        component_count=len(poses),
        occupied_area_ratio=float(np.prod(sizes, axis=1).sum() / (board["width"] * board["height"])),
        legal=bool(is_legal(board, poses, clearance)
                   and metrics["overlap_pairs"] == 0
                   and metrics["boundary_violations"] == 0
                   and metrics["obstacle_pairs"] == 0),
    )
    # With fixed body sizes/board, this is invariant and must never be sold as improvement.
    return metrics
