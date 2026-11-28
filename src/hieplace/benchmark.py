"""Auditable repeat-seed experiments and replayable measurement artifacts."""

from __future__ import annotations

from contextlib import suppress
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
from pathlib import Path
import sys
import time
import tomllib

import numpy as np

from ._json import write_json
from .backend import evaluate, refine
from .metrics import measure
from .model import human_poses, load_json, make_synthetic, make_synthetic_two_modules
from .placement import optimize, random_legal, solve_hpwl
from .visualize import render_comparison, render_summary


_RUN_METHODS = {
    "Random legal": ("random", "poses"),
    "Flat equal-trials": ("flat_equal_trials", "poses"),
    "Hierarchical": ("hierarchical", "poses"),
    "Hierarchy MP stage": ("hierarchical", "mp_poses"),
}
_MATCHED_METHOD = "Flat time-matched"
_SYNTHETIC_BOARDS = {"synthetic_core_27": make_synthetic,
                     "synthetic_two_modules": make_synthetic_two_modules}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _time_matched(board: dict, initial: np.ndarray, budget: float, seed: int,
                  clearance: float, batch_iterations: int, max_rounds: int) -> dict:
    """Run a cheap credible control for at least the measured hierarchy duration.

    One native batch is indivisible. Retain every seed/count so a later machine
    can replay the exact workload instead of pretending wall time is deterministic.
    """
    poses = initial.copy()
    calls, trace = [], []
    attempted = 0
    start = time.perf_counter()
    for turn in range(max_rounds):
        batch_seed = (seed + turn * 104729) % 2**64
        result = refine(board, poses, clearance=clearance, seed=batch_seed,
                        iterations=batch_iterations)
        poses = np.asarray(result["poses"])
        calls.append({"seed": batch_seed, "iterations": batch_iterations,
                      "attempted": result["attempted"], "accepted": result["accepted"]})
        attempted += result["attempted"]
        trace.append([time.perf_counter() - start, evaluate(board, poses)["weighted_hpwl"]])
        if not result["attempted"] or time.perf_counter() - start >= budget:
            break
    elapsed = time.perf_counter() - start
    return {"poses": poses, "runtime_s": elapsed, "requested_budget_s": budget,
            "budget_reached": elapsed >= budget, "rounds": len(calls), "calls": calls,
            "trace": trace, "actual_iterations": attempted}


def run_experiment(config_path: Path, output: Path, *, seeds: list[int] | None = None,
                   boards: list[str] | None = None) -> dict:
    config_path, output = Path(config_path), Path(output)
    root = config_path.resolve().parent
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if seeds is not None:
        config["seeds"] = seeds
        if seeds:
            config["figure_seed"] = seeds[0]
    if boards is not None:
        config["boards"] = boards
    if not config["seeds"] or not config["boards"]:
        raise ValueError("at least one seed and board are required")
    if len(set(config["seeds"])) != len(config["seeds"]) or len(set(config["boards"])) != len(config["boards"]):
        raise ValueError("benchmark boards and seeds must be unique")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "effective_config.json", config)
    selected = []
    for name in config["boards"]:
        factory = _SYNTHETIC_BOARDS.get(name)
        board = factory() if factory else load_json(root / "data/boards" / f"{name}.json")
        if board["name"] != name:
            raise ValueError(f"board name must match benchmark selection: {name}")
        if board.get("source", {}).get("outline_model") == "bounding-box-only":
            raise ValueError(f"Re-import {name} to benchmark its actual Edge.Cuts")
        selected.append(board)
        write_json(output / "inputs" / f"{name}.json", board)
    rows, all_runs = [], []
    started = time.perf_counter()
    gap = config["clearance_mm"]

    def add(board, method, seed, poses, seconds, extra=None):
        metrics = measure(board, np.asarray(poses), gap,
                          alignment_cell=config["alignment_cell_mm"],
                          alignment_tolerance=config["alignment_tolerance_mm"])
        row = {"board": board["name"], "method": method, "seed": seed,
               "runtime_s": seconds, **metrics}
        if extra:
            row.update(extra)
        rows.append(row)
        return metrics

    for board in selected:
        name = board["name"]
        human_method = "Designed reference" if board["source"].get("type") == "synthetic" else "Human"
        human_metrics = add(board, human_method, None, human_poses(board), None)
        if not human_metrics["legal"]:
            print(f"NOTE: {name} source placement is not legal in the declared model", flush=True)
        for seed in config["seeds"]:
            print(f"RUN {name} seed={seed}", flush=True)
            tick = time.perf_counter()
            initial = random_legal(board, seed, gap)
            random_seconds = time.perf_counter() - tick
            random_metrics = add(board, "Random legal", seed, initial, random_seconds)
            tick = time.perf_counter()
            flat = refine(board, initial, seed=seed, clearance=gap,
                          iterations=config["local_iterations"])
            flat["runtime_s"] = time.perf_counter() - tick
            add(board, "Flat equal-trials", seed, flat["poses"], flat["runtime_s"],
                {"actual_iterations": flat["attempted"]})
            hierarchy = optimize(board, initial, seed=seed, clearance=gap,
                                  time_limit=config["milp_time_limit_s"],
                                  iterations=config["local_iterations"],
                                  free_pair_limit=config["free_pair_limit"],
                                  relative_gap=config["milp_relative_gap"],
                                  alignment_cell=config["alignment_cell_mm"],
                                  alignment_tolerance=config["alignment_tolerance_mm"],
                                  alignment_allowance=config["alignment_cost_allowance"],
                                  module_core_travel_mm=config.get("module_core_travel_mm", 2.),
                                  compare_milp=name == config.get("milp_ablation_board"))
            final_metrics = add(board, "Hierarchical", seed, hierarchy["poses"], hierarchy["runtime_s"],
                                {"actual_iterations": hierarchy["stages"]["refinement"]["attempted"],
                                 "mp_success": hierarchy["stages"]["mp"]["success"]})
            add(board, "Hierarchy MP stage", seed, hierarchy["mp_poses"],
                hierarchy["timings"]["hierarchy_s"] + hierarchy["timings"]["mp_s"])
            matched = None
            if config["flat_time_match"]:
                matched = _time_matched(board, initial, hierarchy["runtime_s"], seed, gap,
                                        config["flat_batch_iterations"], config["flat_max_rounds"])
                matched_metrics = add(board, "Flat time-matched", seed, matched["poses"], matched["runtime_s"],
                                      {"actual_iterations": matched["actual_iterations"],
                                       "budget_reached": matched["budget_reached"]})
            run = {"board": name, "seed": seed, "random": {"poses": initial, "runtime_s": random_seconds},
                   "flat_equal_trials": flat, "hierarchical": hierarchy, "flat_time_matched": matched}
            write_json(output / "runs" / f"{name}_seed{seed}.json", run)
            all_runs.append({"board": name, "seed": seed,
                             "path": f"runs/{name}_seed{seed}.json"})
            if seed == config["figure_seed"]:
                layouts = {"Human": human_poses(board), "Random legal": initial,
                           "Flat time-matched": np.asarray(matched["poses"]) if matched else np.asarray(flat["poses"]),
                           "Hierarchical": hierarchy["poses"]}
                metrics = {"Human": human_metrics, "Random legal": random_metrics,
                           "Flat time-matched": matched_metrics if matched else measure(board, np.asarray(flat["poses"]), gap),
                           "Hierarchical": final_metrics}
                render_comparison(board, layouts, metrics, output / "figures" / f"{name}_comparison.png")
            print(f"  cost {random_metrics['weighted_hpwl']:.2f} -> {final_metrics['weighted_hpwl']:.2f}; "
                  f"human {human_metrics['weighted_hpwl']:.2f}; legal={final_metrics['legal']}; "
                  f"time={hierarchy['runtime_s']:.3f}s", flush=True)
            if seed == config["seeds"][0] and name == config["direct_milp_board"]:
                direct = solve_hpwl(board, initial, clearance=gap, reduced=False,
                                    time_limit=config["direct_milp_time_limit_s"],
                                    relative_gap=config["milp_relative_gap"])
                write_json(output / "direct_milp.json", direct)
                # A no-incumbent timeout retains the declared feasible initial pose; it is not an MP solution.
                add(board, "Direct MILP", seed, direct["poses"], direct["runtime_s"],
                    {"mp_success": direct["success"], "solver_status": direct["status"]})
    write_json(output / "metrics.json", rows)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    render_summary([row for row in rows if row["method"] in {
        "Human", "Designed reference", "Random legal", "Flat time-matched", "Hierarchical"}],
        output / "figures" / "benchmark_summary.png")
    sources = {str(p.relative_to(root)): sha256(p)
               for folder in ("src/hieplace", "rust/src") for p in (root / folder).glob("*")
               if p.suffix in (".py", ".rs")}
    packages = {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "matplotlib")}
    for name in ("maturin", "pytest"):
        with suppress(importlib.metadata.PackageNotFoundError):
            packages[name] = importlib.metadata.version(name)
    receipt = {"schema_version": 1, "status": "completed", "runs": all_runs,
               "runtime_s": time.perf_counter() - started,
               "config_sha256": sha256(config_path), "effective_config": config,
               "python": sys.version, "platform": platform.platform(),
               "processor": platform.processor(), "machine": platform.machine(),
               "packages": packages,
               "source_sha256": sources,
               "inputs_sha256": {p.name: sha256(p) for p in (output / "inputs").glob("*.json")},
               "notes": ["Human design time is unmeasured.",
                         "Timing excludes import, random packing and drawing for both optimizer controls.",
                         "Flat time-matched runs stop after a complete native batch and can overshoot the target.",
                         "Replay exact native workload using recorded calls; elapsed time is hardware-dependent.",
                         "Direct MILP has two rotation choices per body; local refinement has four."]}
    write_json(output / "receipt.json", receipt)
    verification = verify_results(output)
    write_json(output / "verification.json", verification)
    return {"output": str(output), "rows": len(rows), "runs": len(all_runs),
            "runtime_s": receipt["runtime_s"], "verification": verification}


def _read_result(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sample_key(row: dict) -> tuple:
    return row["board"], row["seed"], row["method"]


def _result_samples(output: Path, config: dict):
    """Yield the complete set of samples dictated by the effective experiment."""
    methods = dict(_RUN_METHODS)
    if config["flat_time_match"]:
        methods[_MATCHED_METHOD] = ("flat_time_matched", "poses")
    for name in config["boards"]:
        board = load_json(output / "inputs" / f"{name}.json")
        if board["name"] != name:
            raise ValueError(f"saved input does not match board {name}")
        reference = "Designed reference" if board["source"].get("type") == "synthetic" else "Human"
        yield (name, None, reference), board, human_poses(board), {}
        for seed in config["seeds"]:
            run = _read_result(output / "runs" / f"{name}_seed{seed}.json")
            if (run["board"], run["seed"]) != (name, seed):
                raise ValueError(f"saved run identity does not match {name}, seed {seed}")
            for method, (key, pose_key) in methods.items():
                sample = run[key]
                labels = {}
                if method == "Flat equal-trials":
                    labels["actual_iterations"] = sample["attempted"]
                elif method == "Hierarchical":
                    labels.update(actual_iterations=sample["stages"]["refinement"]["attempted"],
                                  mp_success=sample["stages"]["mp"]["success"])
                elif method == _MATCHED_METHOD:
                    labels.update(actual_iterations=sum(call["attempted"] for call in sample["calls"]),
                                  budget_reached=sample["budget_reached"])
                yield (name, seed, method), board, np.asarray(sample[pose_key]), labels
            if seed == config["seeds"][0] and name == config["direct_milp_board"]:
                direct = _read_result(output / "direct_milp.json")
                yield (name, seed, "Direct MILP"), board, np.asarray(direct["poses"]), {
                    "mp_success": direct["success"], "solver_status": direct["status"],
                }


def verify_results(output: Path) -> dict:
    """Verify table coverage, CSV/JSON agreement, and recomputed placement metrics."""
    output = Path(output)
    try:
        rows = _read_result(output / "metrics.json")
        config = _read_result(output / "effective_config.json")
        if not isinstance(rows, list) or not rows:
            raise ValueError("metrics.json must contain a nonempty row list")
        by_key = {_sample_key(row): row for row in rows}
        if len(by_key) != len(rows):
            raise ValueError("duplicate board/seed/method in metrics.json")
        expected = list(_result_samples(output, config))
        keys = {key for key, *_ in expected}
        if by_key.keys() != keys or len(keys) != len(expected):
            raise ValueError(f"wrong board/seed/method coverage, missing={keys - by_key.keys()}, "
                             f"unexpected={by_key.keys() - keys}")
        with (output / "metrics.csv").open(newline="", encoding="utf-8") as stream:
            csv_rows = list(csv.DictReader(stream))
        columns = {field for row in rows for field in row}
        as_csv = [{field: "" if row.get(field) is None else str(row[field])
                   for field in columns} for row in rows]
        if csv_rows != as_csv:
            raise ValueError("metrics.csv does not match metrics.json")
        maximum_error, legal = 0., 0
        for key, board, poses, labels in expected:
            row = by_key[key]
            measured = measure(board, poses, config["clearance_mm"],
                               alignment_cell=config["alignment_cell_mm"],
                               alignment_tolerance=config["alignment_tolerance_mm"])
            errors = [abs(float(measured[k]) - float(row[k])) for k in measured if k != "legal"]
            if (not all(math.isfinite(error) and error <= 1e-7 for error in errors)
                    or measured["legal"] is not row["legal"]
                    or any(type(row[k]) is not type(v) or row[k] != v for k, v in labels.items())):
                raise ValueError(f"measured fields disagree for {key}")
            maximum_error = max(maximum_error, *errors)
            legal += int(measured["legal"])
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise ValueError(f"saved result verification failed: {exc}") from exc
    return {"rows_checked": len(expected), "legal_rows": legal, "maximum_metric_error": maximum_error,
            "mismatches": [], "status": "passed"}


def replay_flat(output: Path, board_name: str, seed: int) -> dict:
    """Replay the archived time-matched control by exact iterations and seeds."""
    board = load_json(output / "inputs" / f"{board_name}.json")
    run = json.loads((output / "runs" / f"{board_name}_seed{seed}.json").read_text())
    config = json.loads((output / "effective_config.json").read_text())
    poses = np.asarray(run["random"]["poses"])
    for call in run["flat_time_matched"]["calls"]:
        poses = np.asarray(refine(board, poses, clearance=config["clearance_mm"],
                                   iterations=call["iterations"], seed=call["seed"])["poses"])
    expected = np.asarray(run["flat_time_matched"]["poses"])
    error = float(np.max(np.abs(poses - expected)))
    if error > 1e-9:
        raise ValueError(f"native replay differs by {error}")
    return {"board": board_name, "seed": seed, "max_pose_error": error,
            "rounds": len(run["flat_time_matched"]["calls"]), "status": "passed"}
