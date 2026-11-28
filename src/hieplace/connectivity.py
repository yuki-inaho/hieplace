"""Shared geometric connectivity proxies, independent of optimizer and reports."""

import numpy as np

from .model import pin_positions


def priority_crossings(board: dict, poses: np.ndarray) -> int:
    """Count proper inter-net crossings of projected core-to-pin straight edges.

    Shared endpoints and edges of the same net do not count. All PCB sides are
    projected into the same plane. This does not represent routed copper.
    """
    segments, ids = [], []
    for net_index, net in enumerate(board["nets"]):
        if not net.get("priority") or len(net["pins"]) < 2:
            continue
        points = pin_positions(net, poses)
        roots = [j for j, p in enumerate(net["pins"])
                 if board["components"][p[0]]["kind"] == "core"]
        if not roots:
            continue
        root = roots[0]
        for j, point in enumerate(points):
            if j != root:
                segments.append([points[root], point])
                ids.append(net_index)
    if len(segments) < 2:
        return 0
    edges = np.asarray(segments)
    a, b = edges[:, 0], edges[:, 1]
    direction = b - a

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    one = cross(direction[:, None], a[None] - a[:, None])
    two = cross(direction[:, None], b[None] - a[:, None])
    three = cross(direction[None], a[:, None] - a[None])
    four = cross(direction[None], b[:, None] - a[None])
    distinct = np.asarray(ids)[:, None] != np.asarray(ids)[None]
    return int(np.count_nonzero(np.triu((one * two < -1e-12) &
                                       (three * four < -1e-12) & distinct, 1)))
