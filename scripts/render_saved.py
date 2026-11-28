"""Regenerate PNG/SVG from archived geometry without rerunning optimization."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from hieplace._json import write_json
from hieplace.model import human_poses, load_json
from hieplace.visualize import render_comparison, render_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    output = args.results
    rows = json.loads((output / "metrics.json").read_text())
    config = json.loads((output / "effective_config.json").read_text())
    for name in config["boards"]:
        board = load_json(output / "inputs" / f"{name}.json")
        seed = config["figure_seed"]
        run = json.loads((output / "runs" / f"{name}_seed{seed}.json").read_text())
        lookup = {row["method"]: row for row in rows if row["board"] == name
                  and row["seed"] in (None, seed)}
        reference = lookup.get("Human", lookup.get("Designed reference"))
        layouts = {"Human": human_poses(board), "Random legal": np.asarray(run["random"]["poses"]),
                   "Flat time-matched": np.asarray(run["flat_time_matched"]["poses"]),
                   "Hierarchical": np.asarray(run["hierarchical"]["poses"])}
        metrics = {"Human": reference, "Random legal": lookup["Random legal"],
                   "Flat time-matched": lookup["Flat time-matched"],
                   "Hierarchical": lookup["Hierarchical"]}
        render_comparison(board, layouts, metrics, output / "figures" / f"{name}_comparison.png")
    render_summary([row for row in rows if row["method"] in {
        "Human", "Designed reference", "Random legal", "Flat time-matched", "Hierarchical"}],
        output / "figures" / "benchmark_summary.png")
    source = Path(__file__).resolve().parents[1] / "src/hieplace/visualize.py"
    write_json(output / "presentation_receipt.json", {
        "status": "rendered_from_saved_measurements", "figure_seed": config["figure_seed"],
        "visualize_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "metrics_sha256": hashlib.sha256((output / "metrics.json").read_bytes()).hexdigest(),
        "changes": "Separated title/subtitle and removed empty method categories; no input, placement or metric changes."})
    print("Rebuilt PNG/SVG from saved inputs, poses and metrics.")


if __name__ == "__main__":
    main()
