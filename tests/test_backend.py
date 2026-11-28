"""Contract tests written before either backend implementation (see evidence)."""

import copy
import math
import random
import unittest

from hieplace.backend import evaluate, refine


def small_board():
    return {
        "schema_version": 1,
        "name": "kernel-contract",
        "width": 30.0,
        "height": 20.0,
        "components": [
            {
                "ref": "U1",
                "width": 4.0,
                "height": 2.0,
                "x": 4.0,
                "y": 5.0,
                "rotation": 0,
                "side": "front",
                "fixed": True,
            },
            {
                "ref": "R1",
                "width": 2.0,
                "height": 2.0,
                "x": 24.0,
                "y": 15.0,
                "rotation": 0,
                "side": "front",
                "fixed": False,
            },
        ],
        "nets": [
            {
                "name": "signal",
                "weight": 3.0,
                "pins": [[0, 2.0, 0.0], [1, -1.0, 0.0]],
                "priority": True,
            },
        ],
        "obstacles": [],
        "source": {},
    }


def human_poses(board):
    return [(c["x"], c["y"], c["rotation"]) for c in board["components"]]


class EvaluationContract(unittest.TestCase):
    def setUp(self):
        self.board = small_board()
        self.poses = human_poses(self.board)

    def test_pin_offsets_and_weights_have_hand_computed_value(self):
        for backend in ("python", "native"):
            value = evaluate(self.board, self.poses, backend=backend)
            self.assertEqual(value["hpwl"], 27.0)
            self.assertEqual(value["weighted_hpwl"], 81.0)
            self.assertEqual(value["overlap_pairs"], 0)
            self.assertEqual(value["boundary_violations"], 0)

    def test_quarter_turn_rotates_pins_and_rectangle_together(self):
        poses = [(4.0, 5.0, 1), (24.0, 15.0, 2)]
        for backend in ("python", "native"):
            # (4, 7) and (25, 15): 21 + 8 = 29.
            self.assertEqual(evaluate(self.board, poses, backend=backend)["hpwl"], 29.0)
            near_edge = [(1.0, 5.0, 1), poses[1]]
            self.assertEqual(evaluate(self.board, near_edge, backend=backend)["boundary_area"], 0.0)
            near_edge[0] = (1.0, 5.0, 0)
            self.assertGreater(
                evaluate(self.board, near_edge, backend=backend)["boundary_area"], 0.0
            )

    def test_clearance_is_required_edge_gap(self):
        poses = [(4.0, 5.0, 0), (7.1, 5.0, 0)]
        for backend in ("python", "native"):
            self.assertEqual(evaluate(self.board, poses, 0.0, backend)["overlap_pairs"], 0)
            self.assertEqual(evaluate(self.board, poses, 0.2, backend)["overlap_pairs"], 1)
            poses[1] = (7.2, 5.0, 0)
            self.assertEqual(evaluate(self.board, poses, 0.2, backend)["overlap_pairs"], 0)
            poses[1] = (7.1, 5.0, 0)

    def test_different_sides_do_not_collide(self):
        self.board["components"][1]["side"] = "back"
        for backend in ("python", "native"):
            value = evaluate(self.board, [(4, 5, 0), (4, 5, 0)], backend=backend)
            self.assertEqual(value["overlap_pairs"], 0)

    def test_obstacles_apply_to_both_sides(self):
        self.board["obstacles"] = [[24.0, 15.0, 1.0, 1.0]]
        self.board["components"][1]["side"] = "back"
        for backend in ("python", "native"):
            value = evaluate(self.board, self.poses, backend=backend)
            self.assertEqual(value["obstacle_pairs"], 1)
            self.assertEqual(value["obstacle_area"], 1.0)

    def test_boundary_uses_full_clearance(self):
        poses = [(2.1, 5.0, 0), self.poses[1]]
        for backend in ("python", "native"):
            self.assertEqual(evaluate(self.board, poses, 0.0, backend)["boundary_violations"], 0)
            self.assertEqual(evaluate(self.board, poses, 0.2, backend)["boundary_violations"], 1)

    def test_multi_pin_hpwl_and_empty_nets(self):
        self.board["nets"] = [
            {"name": "many", "weight": 2.0, "pins": [[0, -2, 0], [0, 2, 0], [1, 0, 0]]},
            {"name": "empty", "weight": 10.0, "pins": []},
            {"name": "single", "weight": 10.0, "pins": [[0, 0, 0]]},
        ]
        for backend in ("python", "native"):
            value = evaluate(self.board, self.poses, backend=backend)
            self.assertEqual(value["hpwl"], 32.0)
            self.assertEqual(value["weighted_hpwl"], 64.0)

    def test_backends_match_on_seeded_random_layouts(self):
        rng = random.Random(1749)
        for _ in range(30):
            poses = [
                (rng.uniform(-3, 33), rng.uniform(-3, 23), rng.randrange(4)) for _ in self.poses
            ]
            py = evaluate(self.board, poses, 0.2, "python")
            rs = evaluate(self.board, poses, 0.2, "native")
            self.assertEqual(py.keys(), rs.keys())
            for key in py:
                self.assertAlmostEqual(py[key], rs[key], places=10, msg=key)

    def test_invalid_board_and_poses_are_rejected(self):
        bad_cases = []
        for field, value in [("width", 0), ("height", math.inf)]:
            board = copy.deepcopy(self.board)
            board[field] = value
            bad_cases.append((board, self.poses, 0.0))
        board = copy.deepcopy(self.board)
        board["nets"][0]["pins"][0][0] = 100
        bad_cases.append((board, self.poses, 0.0))
        board = copy.deepcopy(self.board)
        board["nets"][0]["weight"] = -1
        bad_cases.append((board, self.poses, 0.0))
        board = copy.deepcopy(self.board)
        board["components"][0]["side"] = "invalid"
        bad_cases.append((board, self.poses, 0.0))
        bad_cases.extend(
            [
                (self.board, [(math.nan, 5, 0), self.poses[1]], 0.0),
                (self.board, [(4, 5, 0.5), self.poses[1]], 0.0),
                (self.board, self.poses[:-1], 0.0),
                (self.board, self.poses, -0.1),
            ]
        )
        for board, poses, clearance in bad_cases:
            for backend in ("python", "native"):
                with self.subTest(backend=backend, board=board, poses=poses):
                    with self.assertRaises(ValueError):
                        evaluate(board, poses, clearance, backend)

    def test_unknown_backend_is_not_silent_fallback(self):
        with self.assertRaises(ValueError):
            evaluate(self.board, self.poses, backend="magic")

    def test_raw_native_boundary_rejects_bad_lengths_and_pin_indices(self):
        from hieplace import _native

        with self.assertRaises(ValueError):
            _native.evaluate_raw(10, 10, [(1, 1)], [], [0], [], [], [], 0)
        with self.assertRaises(ValueError):
            _native.evaluate_raw(10, 10, [(1, 1)], [(2, 2, 0)], [0], [[(9, 0, 0)]], [1], [], 0)


class RefinementContract(unittest.TestCase):
    def test_refine_improves_cost_preserves_fixed_and_legality(self):
        board = small_board()
        poses = human_poses(board)
        result = refine(board, poses, clearance=0.2, iterations=6000, seed=17)
        self.assertEqual(tuple(result["poses"][0]), poses[0])
        measured = evaluate(board, result["poses"], 0.2)
        self.assertLess(
            measured["weighted_hpwl"], 0.5 * evaluate(board, poses, 0.2)["weighted_hpwl"]
        )
        self.assertEqual(
            sum(measured[k] for k in ("overlap_pairs", "boundary_violations", "obstacle_pairs")), 0
        )
        self.assertEqual(result["attempted"], 6000)
        self.assertGreater(result["accepted"], 0)
        costs = [row[1] for row in result["trace"]]
        self.assertTrue(all(b <= a + 1e-10 for a, b in zip(costs, costs[1:])))

    def test_refine_is_deterministic_and_does_not_mutate_inputs(self):
        board = small_board()
        poses = human_poses(board)
        saved_board, saved_poses = copy.deepcopy(board), copy.deepcopy(poses)
        kwargs = dict(clearance=0.2, iterations=1000, seed=81)
        first = refine(board, poses, **kwargs)
        second = refine(board, poses, **kwargs)
        self.assertEqual(first, second)
        self.assertEqual(board, saved_board)
        self.assertEqual(poses, saved_poses)

    def test_refine_rejects_infeasible_start(self):
        with self.assertRaises(ValueError):
            refine(small_board(), [(4, 5, 0), (4, 5, 0)], iterations=10)

    def test_refine_rejects_bad_iteration_and_seed(self):
        board = small_board()
        for kwargs in ({"iterations": -1}, {"iterations": 1.2}, {"seed": -2}):
            with self.assertRaises(ValueError):
                refine(board, human_poses(board), **kwargs)

    def test_zero_iterations_and_no_movable_are_identity(self):
        board = small_board()
        poses = human_poses(board)
        self.assertEqual([tuple(x) for x in refine(board, poses, iterations=0)["poses"]], poses)
        for component in board["components"]:
            component["fixed"] = True
        value = refine(board, poses, iterations=100)
        self.assertEqual([tuple(x) for x in value["poses"]], poses)
        self.assertEqual(value["accepted"], 0)
        self.assertEqual(value["attempted"], 0)


if __name__ == "__main__":
    unittest.main()
