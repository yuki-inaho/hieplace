"""Verify pinned inputs and regenerate normalized board JSON, offline by default.

Run from the project root: uv run python data/prepare.py
Pass --download only to restore missing source files from pinned public URLs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from hieplace.kicad import load_board


ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    destination = ROOT / "data/boards"
    destination.mkdir(exist_ok=True)
    for source in manifest["boards"]:
        directory = ROOT / source["local_directory"]
        directory.mkdir(parents=True, exist_ok=True)
        for item in source["files"]:
            path = directory / item["path"]
            if not path.exists() and args.download:
                with urlopen(item["url"], timeout=60) as response:
                    raw = response.read()
                if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                    raise ValueError(f"Download checksum mismatch: {path}")
                path.write_bytes(raw)
            if not path.exists():
                raise FileNotFoundError(f"Missing pinned source: {path}; use --download")
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"Source checksum mismatch: {path}")
        board = load_board(directory / source["pcb"], name=source["name"])
        board["source"]["upstream"] = {k: source[k] for k in ("repository", "commit", "license", "files")}
        target = destination / (source["name"] + ".json")
        target.write_text(json.dumps(board, indent=2, ensure_ascii=False) + "\n")
        print(f"{target.relative_to(ROOT)}: {len(board['components'])} components, {len(board['nets'])} nets")


if __name__ == "__main__":
    main()
