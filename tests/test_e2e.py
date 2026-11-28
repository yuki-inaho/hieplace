"""Run a two-module placement through the CLI and check its saved evidence."""

import csv
import json
import subprocess
import sys

import numpy as np
import pytest

from hieplace.model import is_legal, weighted_hpwl


def _board():
    # Two top-edge attachments compete for the first row of U1.
    bodies = [
        ("J1", "connector", 2, 10, 2, 2),
        ("U1", "core", 10, 10, 4, 3),
        ("U2", "core", 23, 10, 4, 3),
        ("R1", "passive", 8.5, 14, 2.1, 1.2),
        ("R2", "passive", 11.5, 14, 2.1, 1.2),
        ("R3", "passive", 23, 14, 2.1, 1.2),
        ("R4", "passive", 16, 4, 1.6, 0.9),
    ]
    connections = [
        ("P1", 3, [[1, -1.2, 1.4], [3, 0, -0.4]]),
        ("P2", 3, [[1, 1.2, 1.4], [4, 0, -0.4]]),
        ("P3", 3, [[2, 0, 1.4], [5, 0, -0.4]]),
        ("LINK", 1, [[1, 1.8, 0], [2, -1.8, 0]]),
        ("PORT", 1, [[0, 0.8, 0], [6, -0.5, 0]]),
    ]
    return {
        "schema_version": 1, "name": "two_modules", "width": 32, "height": 20,
        "components": [
            {"ref": ref, "kind": kind, "x": x, "y": y, "width": w, "height": h,
             "rotation": 0, "side": "front", "fixed": ref == "J1"}
            for ref, kind, x, y, w, h in bodies
        ],
        "nets": [
            {"name": name, "weight": weight, "priority": weight == 3, "pins": pins}
            for name, weight, pins in connections
        ],
        "obstacles": [[16, 9, 2, 3]],
        "source": {"type": "synthetic"},
    }


def _cli(cwd, *args, check=True):
    return subprocess.run(
        [sys.executable, "-m", "hieplace", *args], cwd=cwd, text=True,
        capture_output=True, check=check, timeout=60,
    )


def test_cli_benchmark_runs_and_verifies_two_module_placement(tmp_path):
    board = _board()
    boards = tmp_path / "data" / "boards"
    boards.mkdir(parents=True)
    (boards / "two_modules.json").write_text(json.dumps(board), encoding="utf-8")

    (tmp_path / "smoke.toml").write_text(
        """schema_version = 1
boards = ["two_modules"]
seeds = [11]
figure_seed = 11
clearance_mm = 0.1
local_iterations = 64
milp_time_limit_s = 5.0
milp_relative_gap = 0.01
free_pair_limit = 2
alignment_cell_mm = 8.0
alignment_tolerance_mm = 0.15
alignment_cost_allowance = 1.01
direct_milp_board = ""
milp_ablation_board = "two_modules"
flat_time_match = true
flat_batch_iterations = 32
flat_max_rounds = 1
""", encoding="utf-8",
    )
    _cli(tmp_path, "benchmark", "--config", "smoke.toml", "--out", "results")

    output = tmp_path / "results"
    run = json.loads((output / "runs" / "two_modules_seed11.json").read_text())
    hierarchy = run["hierarchical"]
    stages = hierarchy["stages"]
    assert stages["grouping"]["success"]
    assert stages["relaxation"]["success"]
    assert stages["relaxation"]["iterations"] > 1
    assert any(record["core"] == "U1" and record["candidates"] == 2 and record["first_row"] == 1
               for record in stages["priority_dp"])
    assert stages["mp"]["success"]
    assert stages["mp"]["fixed_relations"] > 0
    assert stages["mp"]["module_regions"] == stages["mp"]["bounded_cores"] == 2
    comparison = stages["mp_ablation"]
    assert comparison["reduced"]["success"] and comparison["full"]["success"]
    assert comparison["reduced"]["binary_variables"] < comparison["full"]["binary_variables"]
    assert "retained_random_before_polish" not in stages
    assert stages["refinement"]["attempted"] == 64
    assert stages["alignment"]["after"] <= stages["alignment"]["before"]
    assert [name for name, _ in hierarchy["stage_costs"]] == [
        "random", "hierarchy", "mp", "native_refinement", "alignment",
    ]

    initial, mp, final = map(np.asarray, (
        run["random"]["poses"], hierarchy["mp_poses"], hierarchy["poses"],
    ))
    assert all(is_legal(board, poses, clearance=0.1) for poses in (initial, mp, final))
    assert final[0].tolist() == [2, 10, 0]
    assert hierarchy["cost_before"] == pytest.approx(weighted_hpwl(board, initial))
    assert dict(hierarchy["stage_costs"])["mp"] == pytest.approx(weighted_hpwl(board, mp))
    assert hierarchy["cost_after"] == pytest.approx(weighted_hpwl(board, final))
    assert hierarchy["cost_after"] < hierarchy["cost_before"]
    for core, (lower, upper) in stages["module_limits"]["core_bounds"].items():
        index = next(i for i, comp in enumerate(board["components"]) if comp["ref"] == core)
        assert np.all((mp[index, :2] >= np.asarray(lower) - 1e-7)
                      & (mp[index, :2] <= np.asarray(upper) + 1e-7))

    json_path = output / "metrics.json"
    rows = json.loads(json_path.read_text(encoding="utf-8"))
    with (output / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(rows) == len(csv_rows) == 6
    assert {row["method"] for row in rows} == {
        "Designed reference", "Random legal", "Flat equal-trials", "Flat time-matched",
        "Hierarchy MP stage", "Hierarchical",
    }
    assert [row["method"] for row in rows] == [row["method"] for row in csv_rows]
    for row, csv_row in zip(rows, csv_rows):
        assert row["weighted_hpwl"] == float(csv_row["weighted_hpwl"])
    assert (output / "figures" / "two_modules_comparison.png").stat().st_size > 0

    verified = json.loads(_cli(tmp_path, "verify", "--results", "results").stdout)
    assert verified["status"] == "passed"
    assert verified["rows_checked"] == verified["legal_rows"] == len(rows)

    rows[0]["weighted_hpwl"] += 1
    json_path.write_text(json.dumps(rows), encoding="utf-8")
    invalid = _cli(tmp_path, "verify", "--results", "results", check=False)
    assert invalid.returncode == 1
    assert "saved result verification failed" in invalid.stderr
    for corrupted, diagnostic in (
        ([], "nonempty row list"),
        (rows[:-1], "coverage"),
        (rows + rows[1:2], "duplicate board/seed/method"),
    ):
        json_path.write_text(json.dumps(corrupted), encoding="utf-8")
        invalid = _cli(tmp_path, "verify", "--results", "results", check=False)
        assert invalid.returncode == 1
        assert diagnostic in invalid.stderr
