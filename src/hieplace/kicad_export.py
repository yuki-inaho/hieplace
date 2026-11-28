"""Optional, verified KiCad placement export through a separate interpreter.

The project environment does not need pcbnew. A user-selected Python executable
with KiCad installed loads a checked source copy and writes a new placement-only
board. This file also serves as that subprocess's dependency-free worker.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


def _rotate(dx: float, dy: float, quarter_turns: int) -> tuple[float, float]:
    return ((dx, dy), (-dy, dx), (-dx, -dy), (dy, -dx))[quarter_turns]


def _validated_poses(board: dict, poses: Any) -> list[list[float]]:
    try:
        rows = [[float(value) for value in row] for row in poses]
    except (TypeError, ValueError) as exc:
        raise ValueError("poses must be a finite N by 3 array") from exc
    if len(rows) != len(board["components"]) or any(len(row) != 3 for row in rows):
        raise ValueError("poses must have one [x, y, rotation] row per component")
    for row, component in zip(rows, board["components"]):
        if not all(math.isfinite(value) for value in row) or row[2] not in (0, 1, 2, 3):
            raise ValueError("poses must be finite with integer quarter-turn rotation 0..3")
        if component["fixed"] and any(abs(a - b) > 1e-8 for a, b in zip(
                row, [component["x"], component["y"], component["rotation"]])):
            raise ValueError(f"Cannot move fixed footprint {component['ref']}")
        if any(key not in component for key in ("source_anchor", "source_center", "source_angle_deg")):
            raise ValueError("KiCad export requires imported footprint source metadata")
    return rows


def export_board(
    board: dict,
    poses: Any,
    source_pcb: str | Path,
    output: str | Path,
    pcbnew_python: str | Path = "/usr/bin/python3",
) -> dict:
    """Write a separate unrouted KiCad board and return its verification receipt.

    The original file is never opened for writing. Existing tracks, vias and
    every board zone are removed. Non-target footprints (including DNP parts)
    and all fixed footprints retain their original anchors and orientations.
    Export checks coordinates and identities; it is not a fabrication DRC.
    A missing KiCad/pcbnew runtime produces a clear RuntimeError.
    """
    source = Path(source_pcb).resolve(strict=True)
    destination = Path(output).resolve()
    if source == destination or (destination.exists() and os.path.samefile(source, destination)):
        raise ValueError("output must differ from the original source PCB")
    rows = _validated_poses(board, poses)
    if "coordinate_origin_raw" not in board.get("source", {}):
        raise ValueError("KiCad export requires imported board source metadata")
    if board["source"].get("outline_model") == "bounding-box-only":
        raise ValueError("Re-import the source PCB to check its actual Edge.Cuts before export")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_hash != board["source"].get("sha256"):
        raise ValueError("Source PCB SHA-256 checksum differs from the imported board")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hieplace-export-", dir=destination.parent) as directory:
        temporary = Path(directory)
        staged = temporary / "placed.kicad_pcb"
        job_path = temporary / "job.json"
        job = {"board": board, "poses": rows, "source": str(source), "output": str(staged)}
        job_path.write_text(json.dumps(job), encoding="utf-8")
        command = [str(pcbnew_python), str(Path(__file__).resolve()), "--apply-json", str(job_path)]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=180)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"KiCad pcbnew interpreter could not run: {pcbnew_python}: {exc}") from exc
        if result.returncode:
            detail = result.stderr.strip() or result.stdout.strip()
            raise RuntimeError(f"KiCad pcbnew export failed (exit {result.returncode}, {pcbnew_python}): {detail}")
        try:
            receipt = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError("KiCad export worker returned an invalid verification receipt") from exc
        if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
            raise RuntimeError("Original source PCB changed during export; result was not published")
        if not staged.is_file() or staged.stat().st_size == 0:
            raise RuntimeError("KiCad export worker did not produce a non-empty board")
        os.replace(staged, destination)
    receipt.update({"source_sha256": source_hash,
                    "output_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                    "output": str(destination), "source_unchanged": True})
    return receipt


def _footprint_snapshot(footprint: Any, pcbnew: Any) -> dict:
    position = footprint.GetPosition()
    return {"anchor": [pcbnew.ToMM(position.x), pcbnew.ToMM(position.y)],
            "angle": footprint.GetOrientationDegrees(), "layer": footprint.GetLayerName(),
            "locked": footprint.IsLocked()}


def _match_footprints(board: dict, footprints: list, pcbnew: Any) -> dict[int, Any]:
    by_reference = defaultdict(list)
    for footprint in footprints:
        by_reference[footprint.GetReference()].append(footprint)
    matches = {}
    used = set()
    for index, component in enumerate(board["components"]):
        reference = "" if component["ref"].startswith("ANONYMOUS_PAD_") else component["ref"]
        candidates = by_reference.get(reference, [])
        anchor = component["source_anchor"]
        candidates = [f for f in candidates
                      if math.dist(_footprint_snapshot(f, pcbnew)["anchor"], anchor) <= 2e-6]
        if len(candidates) != 1:
            raise ValueError(f"Cannot uniquely match footprint {component['ref']} to source anchor")
        footprint = candidates[0]
        identity = footprint.m_Uuid.AsString()
        if identity in used:
            raise ValueError("Multiple imported components matched the same footprint")
        used.add(identity)
        side = "back" if footprint.GetLayerName() == "B.Cu" else "front"
        if side != component["side"]:
            raise ValueError(f"Footprint side differs: {component['ref']}")
        original_angle = footprint.GetOrientationDegrees()
        if abs((original_angle - component["source_angle_deg"] + 180) % 360 - 180) > 1e-6:
            raise ValueError(f"Footprint orientation differs: {component['ref']}")
        matches[index] = footprint
    return matches


def _verify_saved(job: dict, output_board: Any, originals: dict, target_ids: dict, pcbnew: Any) -> dict:
    board, poses = job["board"], job["poses"]
    saved = {f.m_Uuid.AsString(): f for f in output_board.GetFootprints()}
    if saved.keys() != originals.keys():
        raise ValueError("Export changed footprint identities or population")
    fixed_ids = {target_ids[i] for i, c in enumerate(board["components"])
                 if c["fixed"] or originals[target_ids[i]]["locked"]}
    preserved = fixed_ids | (originals.keys() - set(target_ids.values()))
    for identity, footprint in saved.items():
        snapshot = _footprint_snapshot(footprint, pcbnew)
        if snapshot["layer"] != originals[identity]["layer"]:
            raise ValueError("Export changed a footprint's side")
        if snapshot["locked"] != originals[identity]["locked"]:
            raise ValueError("Export changed a footprint's lock state")
        if identity in preserved and snapshot != originals[identity]:
            raise ValueError("Export moved a fixed or non-target footprint")
    tracks, zones = len(list(output_board.GetTracks())), len(list(output_board.Zones()))
    if tracks or zones:
        raise ValueError("Export still contains tracks, vias, or zones")
    ox, oy = board["source"]["coordinate_origin_raw"]
    expected, observed = defaultdict(list), defaultdict(list)
    for net in board["nets"]:
        for index, dx, dy in net["pins"]:
            x, y, q = poses[index]
            rx, ry = _rotate(dx, dy, int(q))
            expected[index, net["name"]].append((x + rx, y + ry))
    for index, identity in target_ids.items():
        for pad in saved[identity].Pads():
            if pad.GetNetname():
                position = pad.GetPosition()
                observed[index, pad.GetNetname()].append((pcbnew.ToMM(position.x) - ox,
                                                         oy - pcbnew.ToMM(position.y)))
    if expected.keys() != observed.keys():
        raise ValueError("Export changed retained net membership")
    errors = []
    def sort_key(point):
        return round(point[0], 6), round(point[1], 6)
    for key in expected:
        if len(expected[key]) != len(observed[key]):
            raise ValueError("Export changed retained pad multiplicity")
        errors.extend(math.dist(a, e) for a, e in zip(sorted(observed[key], key=sort_key),
                                                     sorted(expected[key], key=sort_key)))
    maximum = max(errors, default=0.0)
    if maximum > 2e-6:
        raise ValueError(f"Exported pin coordinates differ by {maximum} mm")
    return {"footprints_retained": len(saved), "fixed_footprints_preserved": len(fixed_ids),
            "non_target_footprints_preserved": len(preserved - fixed_ids),
            "tracks_after": tracks, "zones_after": zones, "pins_verified": len(errors),
            "max_pin_error_mm": maximum}


def _apply_with_pcbnew(job: dict) -> dict:
    try:
        import pcbnew
    except ImportError as exc:
        raise RuntimeError("pcbnew is unavailable; choose a Python interpreter with KiCad installed") from exc
    board, poses = job["board"], job["poses"]
    native = pcbnew.LoadBoard(job["source"])
    if native is None:
        raise ValueError("KiCad could not load the source PCB")
    footprints = list(native.GetFootprints())
    originals = {f.m_Uuid.AsString(): _footprint_snapshot(f, pcbnew) for f in footprints}
    matches = _match_footprints(board, footprints, pcbnew)
    target_ids = {i: f.m_Uuid.AsString() for i, f in matches.items()}
    for i, footprint in matches.items():
        component = board["components"][i]
        source_pose = [component["x"], component["y"], component["rotation"]]
        if footprint.IsLocked() and math.dist(poses[i], source_pose) > 1e-8:
            raise ValueError(f"Cannot move KiCad-locked footprint {component['ref']}; re-import the board")
    tracks, zones = list(native.GetTracks()), list(native.Zones())
    via_count = sum(isinstance(item, pcbnew.PCB_VIA) for item in tracks)
    for item in tracks + zones:
        # Delete keeps C++ ownership and destroys removed items. Remove hands
        # ownership to SWIG; KiCad 9.0.2 then faults during garbage collection.
        native.Delete(item)
    ox, oy = board["source"]["coordinate_origin_raw"]
    moved = []
    for index, component in enumerate(board["components"]):
        if component["fixed"] or matches[index].IsLocked():
            continue
        x, y, q = poses[index]
        ax, ay = component["source_anchor"]
        cx, cy = component["source_center"]
        # The mathematical anchor-center offset is (ax-cx, cy-ay).
        rx, ry = _rotate(ax - cx, cy - ay, int(q))
        footprint = matches[index]
        footprint.SetOrientationDegrees(component["source_angle_deg"] + 90 * q)
        footprint.SetPosition(pcbnew.VECTOR2I(pcbnew.FromMM(ox + x + rx),
                                             pcbnew.FromMM(oy - y - ry)))
        if _footprint_snapshot(footprint, pcbnew) != originals[target_ids[index]]:
            moved.append(component["ref"])
    native.BuildConnectivity()
    if not pcbnew.SaveBoard(job["output"], native):
        raise RuntimeError("KiCad failed to save the placement-only board")
    saved = pcbnew.LoadBoard(job["output"])
    receipt = _verify_saved(job, saved, originals, target_ids, pcbnew)
    receipt.update({"format": "KiCad placement-only; routing removed",
                    "pcbnew_version": pcbnew.GetBuildVersion(), "moved_refs": moved,
                    "tracks_and_vias_removed": len(tracks), "vias_removed": via_count,
                    "zones_removed": len(zones),
                    "limitations": ["No manufacturing DRC or routing validation",
                                    "All zones including rule areas removed",
                                    "Non-target/DNP footprints and their pads remain at original positions"]})
    return receipt


def _worker_main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] != "--apply-json":
        raise ValueError("This worker requires --apply-json JOB_PATH")
    job = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    print(json.dumps(_apply_with_pcbnew(job)))


if __name__ == "__main__":
    try:
        _worker_main()
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(1)
