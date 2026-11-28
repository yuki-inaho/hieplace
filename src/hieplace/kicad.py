"""Dependency-free KiCad footprint/net importer for placement experiments.

This module imports placement geometry, not routing design rules. Courtyards
are conservative axis-aligned rectangles. Side assignment never changes.
KiCad's stored back-side coordinates are already mirrored; no second mirror
is applied. Input footprints may have arbitrary angles, while later rotations
are quarter turns relative to their imported orientation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
from itertools import combinations, pairwise
import math
from pathlib import Path
import re
from typing import Any


_TOKEN = re.compile(r'\s*(\(|\)|"(?:\\.|[^"\\])*"|[^\s()]+)')
_POWER = re.compile(r'(?:^|[/_])(?:GND|AGND|DGND|VCC|VDD|VSS|VBUS|VIN|VOUT|VREF|PWR)(?:$|[/_\d])|^[+-]?\d+(?:[Vv.]\d*)?[Vv]?$|(?:^|[/_])\+?\d+[Vv]\d*')


def parse_sexpr(text: str) -> list[Any]:
    """Parse one complete S-expression; reject incomplete or trailing input."""
    stack: list[list[Any]] = []
    root: list[Any] | None = None
    position = 0
    for match in _TOKEN.finditer(text):
        if text[position:match.start()].strip():
            raise ValueError("Invalid S-expression token")
        position = match.end()
        token = match.group(1)
        if token == '(':
            child: list[Any] = []
            if stack:
                stack[-1].append(child)
            elif root is not None:
                raise ValueError("Multiple root S-expressions")
            else:
                root = child
            stack.append(child)
        elif token == ')':
            if not stack:
                raise ValueError("Unbalanced closing parenthesis")
            stack.pop()
        else:
            if not stack:
                raise ValueError("Atom outside root S-expression")
            if token.startswith('"'):
                if not token.endswith('"'):
                    raise ValueError("Unterminated quoted string")
                token = re.sub(r'\\([\\"])', r'\1', token[1:-1])
            stack[-1].append(token)
    if stack or root is None or text[position:].strip():
        raise ValueError("Unbalanced or empty S-expression")
    return root


def _children(node: list[Any], key: str) -> list[list[Any]]:
    return [v for v in node[1:] if isinstance(v, list) and v and v[0] == key]


def _first(node: list[Any], key: str, default: Any = None) -> Any:
    return next(iter(_children(node, key)), default)


def _xy(node: list[Any], key: str) -> tuple[float, float]:
    item = _first(node, key)
    if item is None or len(item) < 3:
        raise ValueError(f"Missing {key} coordinates")
    return float(item[1]), float(item[2])


def _arc_points(shape: list[Any]) -> list[tuple[float, float]]:
    """Return exact axis extrema of the circular arc through start/mid/end."""
    points = [_xy(shape, key) for key in ("start", "mid", "end")]
    (ax, ay), (bx, by), (cx, cy) = points
    determinant = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(determinant) < 1e-12:
        return points
    aa, bb, cc = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    ux = (aa * (by - cy) + bb * (cy - ay) + cc * (ay - by)) / determinant
    uy = (aa * (cx - bx) + bb * (ax - cx) + cc * (bx - ax)) / determinant
    start, middle, end = [math.atan2(y - uy, x - ux) for x, y in points]
    tau = 2 * math.pi
    ccw_span = (end - start) % tau
    ccw = (middle - start) % tau <= ccw_span + 1e-12
    span = ccw_span if ccw else (start - end) % tau
    radius = math.hypot(ax - ux, ay - uy)
    for angle in (0, math.pi / 2, math.pi, 3 * math.pi / 2):
        delta = (angle - start) % tau if ccw else (start - angle) % tau
        if delta <= span + 1e-12:
            points.append((ux + radius * math.cos(angle), uy + radius * math.sin(angle)))
    return points


def _shape_points(shape: list[Any]) -> list[tuple[float, float]]:
    kind = shape[0]
    if kind.endswith("_arc") and _first(shape, "mid") is not None:
        return _arc_points(shape)
    if kind.endswith("_circle"):
        x, y = _xy(shape, "center")
        ex, ey = _xy(shape, "end")
        r = math.hypot(ex - x, ey - y)
        return [(x - r, y - r), (x + r, y + r)]
    points = []
    for key in ("start", "end", "mid"):
        if _first(shape, key) is not None:
            points.append(_xy(shape, key))
    pts = _first(shape, "pts", [])
    points.extend((float(p[1]), float(p[2])) for p in pts[1:] if p[0] == "xy")
    if kind.endswith("_rect") and len(points) >= 2:
        (x1, y1), (x2, y2) = points[:2]
        return [(x1, y1), (x1, y2), (x2, y1), (x2, y2)]
    return points


def _bounds(points: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    if not points:
        raise ValueError("Geometry has no points")
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


def _outline_geometry(edges: list) -> tuple:
    """Return world bounds and rectangles outside closed, orthogonal Edge.Cuts."""
    segments = []
    for shape in edges:
        kind = shape[0]
        if kind == "gr_line":
            points = [_xy(shape, "start"), _xy(shape, "end")]
        elif kind == "gr_rect":
            (x1, y1), (x2, y2) = (_xy(shape, key) for key in ("start", "end"))
            points = [(x1, y1), (x1, y2), (x2, y2), (x2, y1), (x1, y1)]
        elif kind == "gr_poly":
            if any(vertex[0] != "xy" for vertex in _first(shape, "pts", [])[1:]):
                raise ValueError("Unsupported curved Edge.Cuts polygon")
            points = _shape_points(shape)
            if len(points) < 4:
                raise ValueError("Edge.Cuts polygon needs at least four vertices")
            if points[-1] != points[0]:
                points.append(points[0])
        else:
            raise ValueError(f"Unsupported Edge.Cuts shape: {kind}; use closed orthogonal outlines")
        segments.extend(pairwise(points))
    endpoints = Counter(point for segment in segments for point in segment)
    if not endpoints or any(degree != 2 for degree in endpoints.values()):
        raise ValueError("Edge.Cuts must consist of closed, non-touching contours")
    if any(not all(math.isfinite(c) for c in point) for point in endpoints):
        raise ValueError("Edge.Cuts coordinates must be finite")
    if any(sum(a == b for a, b in zip(*segment)) != 1 for segment in segments):
        raise ValueError("Edge.Cuts segments must be nonzero and axis-aligned")
    boxes = [_bounds(list(segment)) for segment in segments]
    for (seg1, a), (seg2, b) in combinations(zip(segments, boxes), 2):
        dx = min(a[2], b[2]) - max(a[0], b[0])
        dy = min(a[3], b[3]) - max(a[1], b[1])
        if dx >= 0 and dy >= 0 and (dx > 0 or dy > 0 or set(seg1).isdisjoint(seg2)):
            raise ValueError("Edge.Cuts contours intersect or overlap")
    xmin, ymin, xmax, ymax = _bounds(list(endpoints))
    xs = sorted({x for x, _ in endpoints})
    outside = []
    for left, right in pairwise(xs):
        # Each slab intersects only horizontal sides. Even/odd parity also covers holes.
        boundaries = sorted(y1 for x1, y1, x2, y2 in boxes
                            if y1 == y2 and x1 <= left < right <= x2)
        if len(boundaries) % 2:
            raise ValueError("Edge.Cuts contour has an odd number of crossings")
        for low, high in zip([ymin, *boundaries[1::2]], [*boundaries[::2], ymax]):
            if high > low:
                outside.append([(left + right) / 2 - xmin, ymax - (low + high) / 2,
                                right - left, high - low])
    return (xmin, ymin, xmax, ymax), outside


def _footprint_keepouts(tree: list, xmin: float, ymax: float) -> list[list[float]]:
    """Conservatively bound footprint prohibition areas on both board sides."""
    rectangles = []
    for zone in _children(tree, "zone"):
        keepout = _first(zone, "keepout", [])
        if _first(keepout, "footprints") != ["footprints", "not_allowed"]:
            continue
        polygons = _children(zone, "polygon")
        if not polygons:
            raise ValueError("Footprint keepout has no polygon")
        for polygon in polygons:
            vertices = _first(polygon, "pts", [])[1:]
            if not all(p[0] == "xy" for p in vertices):
                raise ValueError("Unsupported curved footprint keepout")
            x1, y1, x2, y2 = _bounds(_shape_points(polygon))
            if not all(map(math.isfinite, (x1, y1, x2, y2))) or x1 >= x2 or y1 >= y2:
                raise ValueError("Footprint keepout has invalid bounds")
            rectangles.append([(x1 + x2) / 2 - xmin, ymax - (y1 + y2) / 2, x2 - x1, y2 - y1])
    return rectangles


def _transform(x: float, y: float, ox: float, oy: float, angle: float) -> tuple[float, float]:
    """Transform local coordinates into KiCad's down-positive world frame."""
    a = math.radians(angle)
    return ox + x * math.cos(a) + y * math.sin(a), oy - x * math.sin(a) + y * math.cos(a)


def _reference(fp: list[Any]) -> str:
    for prop in _children(fp, "property"):
        if len(prop) > 2 and prop[1] == "Reference":
            return str(prop[2])
    for item in _children(fp, "fp_text"):
        if len(item) > 2 and item[1] == "reference":
            return str(item[2])
    raise ValueError("Footprint has no reference")


def _geometry(fp: list[Any], ox: float, oy: float, angle: float) -> tuple[list[tuple[float, float]], str]:
    for suffix, label in ((".CrtYd", "courtyard"), (".Fab", "fabrication")):
        local = []
        for shape in fp[1:]:
            if not isinstance(shape, list) or not shape or not str(shape[0]).startswith("fp_"):
                continue
            layer = _first(shape, "layer", [None, ""])[1]
            if str(layer).endswith(suffix) and shape[0] != "fp_text":
                local.extend(_shape_points(shape))
        if local:
            x1, y1, x2, y2 = _bounds(local)
            envelope = [(x1, y1), (x1, y2), (x2, y1), (x2, y2)]
            return [_transform(x, y, ox, oy, angle) for x, y in envelope], label
    points = []
    for pad in _children(fp, "pad"):
        px, py = _xy(pad, "at")
        sx, sy = _xy(pad, "size")
        px, py = _transform(px, py, ox, oy, angle)
        at = _first(pad, "at")
        # Stored pad orientation is board-global, not an extra footprint rotation.
        pad_angle = float(at[3]) if len(at) > 3 else angle
        for dx in (-sx / 2, sx / 2):
            for dy in (-sy / 2, sy / 2):
                points.append(_transform(dx, dy, px, py, pad_angle))
    return points, "pad-bounds"


def load_board(
    path: str | Path,
    name: str | None = None,
    *,
    exclude_dnp: bool = True,
    clip_fixed_overhang: bool = True,
) -> dict[str, Any]:
    """Import KiCad placement and retain provenance/limitations in the result.

    Non-electrical padless graphics and explicitly marked DNP parts are
    excluded with an auditable membership record. Fixed connector occupancy
    is intersected with the board rectangle; this models occupied board area,
    not physical shrinkage. Original geometry and world pin positions survive.
    Test points,
    fiducials, connectors and mounting holes are fixed. All remaining copper
    pad nets are kept, including power and one-pin nets. Priority is a stated
    heuristic, never inferred from the human placement coordinates.
    """
    path = Path(path)
    raw = path.read_bytes()
    tree = parse_sexpr(raw.decode("utf-8"))
    if not tree or tree[0] != "kicad_pcb":
        raise ValueError("Expected kicad_pcb root")
    edges = [node for node in tree[1:] if isinstance(node, list) and node
             and str(node[0]).startswith("gr_")
             and _first(node, "layer", [None, ""])[1] == "Edge.Cuts"]
    if not edges:
        raise ValueError("Board has no Edge.Cuts outline")
    (xmin, ymin, xmax, ymax), cutouts = _outline_geometry(edges)
    keepouts = _footprint_keepouts(tree, xmin, ymax)
    net_names = {str(n[1]): str(n[2]) for n in _children(tree, "net") if len(n) > 2}
    components = []
    pins: dict[str, list[list[float | int]]] = defaultdict(list)
    excluded = []
    excluded_dnp = []
    clipped = []
    original_pin_counts: dict[str, int] = defaultdict(int)
    pad_records = []
    refs: set[str] = set()
    anonymous_count = 0
    for fp in _children(tree, "footprint") + _children(tree, "module"):
        ref = _reference(fp)
        if any(_first(shape, "layer") == ["layer", "Edge.Cuts"]
               for shape in fp if isinstance(shape, list) and shape):
            raise ValueError(f"Unsupported footprint Edge.Cuts in {ref}; use board-level outlines")
        if any(_first(_first(zone, "keepout", []), "footprints") == ["footprints", "not_allowed"]
               for zone in _children(fp, "zone")):
            raise ValueError(f"Unsupported footprint-local placement keepout in {ref}")
        pads = _children(fp, "pad")
        for pad in pads:
            net = _first(pad, "net")
            if net is not None and len(net) > 1 and str(net[1]) != "0":
                net_name = str(net[2]) if len(net) > 2 else net_names.get(str(net[1]), str(net[1]))
                if net_name:
                    original_pin_counts[net_name] += 1
        if not pads:
            excluded.append(ref)
            continue
        if exclude_dnp and "dnp" in _first(fp, "attr", []):
            excluded_dnp.append(ref)
            continue
        anonymous = not ref.strip()
        if anonymous:
            anonymous_count += 1
            ref = f"ANONYMOUS_PAD_{anonymous_count}"
        if ref in refs:
            raise ValueError(f"Duplicate footprint reference: {ref}")
        refs.add(ref)
        ox, oy = _xy(fp, "at")
        at = _first(fp, "at")
        angle = float(at[3]) if len(at) > 3 else 0.0
        geometry, geometry_source = _geometry(fp, ox, oy, angle)
        x1, y1, x2, y2 = _bounds(geometry)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Footprint {ref} has degenerate placement geometry")
        kind = ("connector" if re.match(r"^(?:J|P|CN)\d", ref)
                else "passive" if re.match(r"^(?:R|C|L|FB)\d", ref) else "other")
        locked = _first(fp, "locked")
        fixed = (anonymous or kind == "connector" or bool(re.match(r"^(?:H|MH|TP|FID)\d", ref))
                 or "locked" in fp or locked in (["locked"], ["locked", "yes"]))
        if clip_fixed_overhang and fixed and kind == "connector" and (x1 < xmin or y1 < ymin or x2 > xmax or y2 > ymax):
            original_rect = [(x1 + x2) / 2 - xmin, ymax - (y1 + y2) / 2, x2 - x1, y2 - y1]
            x1, y1, x2, y2 = max(x1, xmin), max(y1, ymin), min(x2, xmax), min(y2, ymax)
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Fixed connector {ref} occupies no board area")
            clipped.append({
                "ref": ref, "original_rect": original_rect,
                "clipped_rect": [(x1 + x2) / 2 - xmin, ymax - (y1 + y2) / 2, x2 - x1, y2 - y1],
                "reason": "Fixed connector occupancy intersected with board rectangle; physical geometry unchanged",
            })
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        component = {
            "ref": ref, "x": cx - xmin, "y": ymax - cy,
            "width": x2 - x1, "height": y2 - y1, "rotation": 0,
            "side": "back" if _first(fp, "layer", [None, "F.Cu"])[1] == "B.Cu" else "front",
            "fixed": fixed, "kind": kind, "geometry_source": geometry_source,
            "footprint": str(fp[1]), "pad_count": len(pads),
            "source_angle_deg": angle, "source_anchor": [ox, oy],
            "source_center": [cx, cy],
        }
        index = len(components)
        components.append(component)
        for pad in pads:
            net = _first(pad, "net")
            if net is None or len(net) < 2 or str(net[1]) == "0":
                continue
            net_name = str(net[2]) if len(net) > 2 else net_names.get(str(net[1]), str(net[1]))
            if not net_name:
                continue
            px, py = _xy(pad, "at")
            px, py = _transform(px, py, ox, oy, angle)
            pins[net_name].append([index, px - cx, cy - py])
            pad_records.append({"ref": ref, "number": str(pad[1]), "net": net_name,
                                "x": px - xmin, "y": ymax - py})
    if not components:
        raise ValueError("Board has no physical components")
    core_candidates = [(c["pad_count"], i) for i, c in enumerate(components) if re.match(r"^U\d", c["ref"])]
    core = max(core_candidates)[1] if core_candidates else None
    if core is not None:
        components[core]["kind"] = "core"
    nets = []
    for net_name in sorted(pins):
        members = {int(p[0]) for p in pins[net_name]}
        priority = core in members and 1 < len(members) <= 8 and not bool(_POWER.search(net_name))
        nets.append({"name": net_name, "pins": pins[net_name], "priority": priority,
                     "weight": 3.0 if priority else 1.0})
    exact_rectangle = len(edges) == 1 and edges[0][0] == "gr_rect"
    return {
        "schema_version": 1, "name": name or path.stem,
        "width": xmax - xmin, "height": ymax - ymin,
        "components": components, "nets": nets, "obstacles": cutouts + keepouts,
        "outline": [[0.0, 0.0], [xmax - xmin, 0.0], [xmax - xmin, ymax - ymin], [0.0, ymax - ymin]],
        "source": {
            "file": path.name, "sha256": hashlib.sha256(raw).hexdigest(),
            "format": "KiCad", "coordinate_origin_raw": [xmin, ymax],
            "outline_model": "exact-rectangle" if exact_rectangle else "orthogonal-with-obstacles",
            "outline_obstacles": len(cutouts),
            "footprint_keepouts": len(keepouts),
            "edge_graphics": len(edges), "excluded_footprints": excluded,
            "excluded_dnp": excluded_dnp,
            "clipped_fixed_occupancy": clipped,
            "net_membership_changes": {
                net_name: {"before_pins": count, "after_pins": len(pins.get(net_name, []))}
                for net_name, count in sorted(original_pin_counts.items())
                if count != len(pins.get(net_name, []))
            },
            "priority_rule": "Largest U by pad count; non-power nets with 2..8 component members; weight 3, others 1",
            "fixed_rule": "J/P/CN connectors, H/MH holes, TP testpoints, FID fiducials, anonymous pad footprints, locked footprints",
            "pad_positions": pad_records,
        },
    }
