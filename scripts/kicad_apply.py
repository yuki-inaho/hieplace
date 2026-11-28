"""Export placement JSON to a separate, unrouted KiCad board.

Usage: uv run python scripts/kicad_apply.py BOARD_JSON POSES_JSON SOURCE_PCB OUTPUT_PCB
POSES_JSON may be an N by 3 array or an object containing a "poses" array.
"""

import argparse
import json
from pathlib import Path

from hieplace.kicad_export import export_board


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board_json", type=Path)
    parser.add_argument("poses_json", type=Path)
    parser.add_argument("source_pcb", type=Path)
    parser.add_argument("output_pcb", type=Path)
    parser.add_argument("--pcbnew-python", default="/usr/bin/python3")
    parser.add_argument("--receipt", type=Path, help="Optional verification receipt JSON path")
    args = parser.parse_args()
    board = json.loads(args.board_json.read_text(encoding="utf-8"))
    poses = json.loads(args.poses_json.read_text(encoding="utf-8"))
    if isinstance(poses, dict):
        poses = poses["poses"]
    receipt = export_board(board, poses, args.source_pcb, args.output_pcb, args.pcbnew_python)
    text = json.dumps(receipt, indent=2) + "\n"
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
