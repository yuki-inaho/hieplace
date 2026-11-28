"""Audit imported human geometry and compare pin coordinates with KiCad.

The ordinary dataset audit requires only project dependencies. An independent
pin oracle additionally requires KiCad's pcbnew in /usr/bin/python3 and is
enabled with --pcbnew-python /usr/bin/python3.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import subprocess

from hieplace.kicad import load_board


ROOT = Path(__file__).resolve().parent.parent


def geometry_audit(board: dict) -> dict:
    components = board["components"]
    outside = []
    overlaps = {"0.0": [], "0.1": []}
    for i, component in enumerate(components):
        x, y, w, h = (component[k] for k in ("x", "y", "width", "height"))
        if min(x - w / 2, y - h / 2, board["width"] - x - w / 2,
               board["height"] - y - h / 2) < -1e-8:
            outside.append(component["ref"])
        for other in components[:i]:
            if component["side"] != other["side"]:
                continue
            for clearance in (0.0, 0.1):
                dx = (w + other["width"]) / 2 + clearance - abs(x - other["x"])
                dy = (h + other["height"]) / 2 + clearance - abs(y - other["y"])
                if min(dx, dy) > 1e-8:
                    overlaps[str(clearance)].append({
                        "refs": [component["ref"], other["ref"]],
                        "penetration_mm": min(dx, dy),
                        "both_fixed": component["fixed"] and other["fixed"],
                    })
    area = board["width"] * board["height"]
    return {
        "name": board["name"], "components": len(components),
        "nets": len(board["nets"]), "pins": sum(len(n["pins"]) for n in board["nets"]),
        "side_counts": dict(Counter(c["side"] for c in components)),
        "fixed_count": sum(c["fixed"] for c in components),
        "width_mm": board["width"], "height_mm": board["height"],
        "density_by_side": {side: sum(c["width"] * c["height"] for c in components if c["side"] == side) / area
                            for side in ("front", "back")},
        "outside_refs": outside, "spacing_violations_by_clearance_mm": overlaps,
        "dnp_exclusions": board["source"]["excluded_dnp"],
        "clipped_refs": [item["ref"] for item in board["source"]["clipped_fixed_occupancy"]],
    }


def oracle_check(board: dict, path: Path, interpreter: str) -> dict:
    program = '''import pcbnew,json,sys
b=pcbnew.LoadBoard(sys.argv[1]);records=[];locked=[]
for f in b.GetFootprints():
 if f.IsLocked():
  locked.append([f.GetReference(),pcbnew.ToMM(f.GetPosition().x),pcbnew.ToMM(f.GetPosition().y)])
 for p in f.Pads():
  if p.GetNetname():
   records.append([f.GetReference(),p.GetNumber(),p.GetNetname(),pcbnew.ToMM(p.GetPosition().x),pcbnew.ToMM(p.GetPosition().y)])
print(json.dumps({"version":pcbnew.GetBuildVersion(),"pins":records,"locked":locked}))
'''
    result = subprocess.run([interpreter, "-c", program, str(path)], check=True, capture_output=True, text=True)
    oracle = json.loads(result.stdout)
    actual, expected = defaultdict(list), defaultdict(list)
    ox, oy = board["source"]["coordinate_origin_raw"]
    excluded = set(board["source"]["excluded_dnp"])
    for pin in board["source"]["pad_positions"]:
        ref = "" if pin["ref"].startswith("ANONYMOUS_PAD_") else pin["ref"]
        actual[ref, pin["number"], pin["net"]].append((pin["x"] + ox, oy - pin["y"]))
    for ref, number, net, x, y in oracle["pins"]:
        if ref not in excluded:
            expected[ref, number, net].append((x, y))
    if actual.keys() != expected.keys():
        raise AssertionError("Imported pin identity differs from KiCad")
    errors = []
    for key in actual:
        if len(actual[key]) != len(expected[key]):
            raise AssertionError(f"Pin multiplicity differs: {key}")
        errors.extend(math.dist(a, e) for a, e in zip(sorted(actual[key]), sorted(expected[key])))
    maximum = max(errors, default=0.0)
    if maximum > 1e-6:
        raise AssertionError(f"Pin coordinate mismatch: {maximum} mm")
    imported_locks = []
    for component in board["components"]:
        ref = "" if component["ref"].startswith("ANONYMOUS_PAD_") else component["ref"]
        if any(ref == name and math.dist(component["source_anchor"], (x, y)) <= 1e-6
               for name, x, y in oracle["locked"]):
            if not component["fixed"]:
                raise AssertionError(f"KiCad-locked footprint imported as movable: {component['ref']}")
            imported_locks.append(component["ref"])
    return {"board": board["name"], "pins_checked": len(errors),
            "max_position_error_mm": maximum, "locks_checked": len(imported_locks),
            "locked_refs": sorted(imported_locks), "oracle": "KiCad pcbnew " + oracle["version"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcbnew-python")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    audits, oracles = [], []
    for source in manifest["boards"]:
        path = ROOT / source["local_directory"] / source["pcb"]
        board = load_board(path, name=source["name"])
        audits.append(geometry_audit(board))
        if args.pcbnew_python:
            oracles.append(oracle_check(board, path, args.pcbnew_python))
    (ROOT / "evidence/kicad_geometry_audit.json").write_text(json.dumps(audits, indent=2) + "\n")
    if oracles:
        (ROOT / "evidence/kicad_oracle_summary.json").write_text(json.dumps(oracles, indent=2) + "\n")
    print(json.dumps({"geometry": audits, "oracle": oracles}, indent=2))


if __name__ == "__main__":
    main()
