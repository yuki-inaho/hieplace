"""Independent, hand-calculated KiCad import contracts."""

from pathlib import Path
import tempfile
import unittest

from hieplace.kicad import load_board, parse_sexpr
from hieplace.model import human_poses, is_legal


BOARD = '''(kicad_pcb (version 20241229)
  (net 0 "") (net 1 "SIG") (net 2 "GND")
  (gr_rect (start 10 20) (end 30 40) (layer "Edge.Cuts"))
  (footprint "IC" (layer "F.Cu") (at 20 30 90)
    (property "Reference" "U1")
    (fp_rect (start -2 -1) (end 2 1) (layer "F.CrtYd"))
    (pad "1" smd rect (at 1 0 90) (size 0.4 0.6) (layers "F.Cu") (net 1 "SIG"))
    (pad "2" smd rect (at -1 0 90) (size 0.4 0.6) (layers "F.Cu") (net 2 "GND")))
  (footprint "Resistor" (layer "B.Cu") (at 15 25 180)
    (property "Reference" "R1")
    (fp_rect (start -1 -0.5) (end 1 0.5) (layer "B.CrtYd"))
    (pad "1" smd rect (at 1 0.5 180) (size 0.2 0.2) (layers "B.Cu") (net 1 "SIG"))
    (pad "2" smd rect (at -1 -0.5 180) (size 0.2 0.2) (layers "B.Cu") (net 2 "GND")))
  (footprint "Connector" (layer "F.Cu") (at 12 32)
    (fp_text reference "J1" (at 0 0))
    (fp_rect (start -1 -1) (end 1 1) (layer "F.CrtYd"))
    (pad "1" thru_hole circle (at 0 0) (size 1 1) (layers "*.Cu") (net 1 "SIG")))
  (footprint "Logo" (layer "F.Cu") (at 20 20) (property "Reference" "LOGO1")))'''


class KiCadTests(unittest.TestCase):
    def board(self, text=BOARD):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.kicad_pcb"
            path.write_text(text)
            return load_board(path, name="fixture")

    def test_nested_s_expression_and_escaped_string(self):
        self.assertEqual(parse_sexpr('(x "a \\\"quote\\\"" (y -1.2))'),
                         ["x", 'a "quote"', ["y", "-1.2"]])

    def test_unbalanced_s_expression_is_rejected(self):
        for text in ['(x', 'x)', '(x) (y)']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_sexpr(text)

    def test_dimensions_and_layer_assignment(self):
        board = self.board()
        self.assertEqual((board["width"], board["height"]), (20.0, 20.0))
        self.assertEqual(board["name"], "fixture")
        self.assertEqual(len(board["components"]), 3)
        components = {c["ref"]: c for c in board["components"]}
        self.assertEqual(components["R1"]["side"], "back")
        self.assertTrue(components["J1"]["fixed"])
        self.assertFalse(components["U1"]["fixed"])
        self.assertEqual(components["U1"]["kind"], "core")
        self.assertEqual(board["source"]["excluded_footprints"], ["LOGO1"])

    def test_rotation_uses_pin_positions_and_math_y_axis(self):
        board = self.board()
        byref = {c["ref"]: (i, c) for i, c in enumerate(board["components"])}
        core_idx, core = byref["U1"]
        self.assertAlmostEqual(core["x"], 10.0)
        self.assertAlmostEqual(core["y"], 10.0)
        self.assertAlmostEqual(core["width"], 2.0)
        self.assertAlmostEqual(core["height"], 4.0)
        net = next(n for n in board["nets"] if n["name"] == "SIG")
        pin = next(p for p in net["pins"] if p[0] == core_idx)
        self.assertAlmostEqual(core["x"] + pin[1], 10.0)
        self.assertAlmostEqual(core["y"] + pin[2], 11.0)

    def test_back_footprint_is_not_mirrored_twice(self):
        board = self.board()
        idx = next(i for i, c in enumerate(board["components"]) if c["ref"] == "R1")
        c = board["components"][idx]
        net = next(n for n in board["nets"] if n["name"] == "SIG")
        pin = next(p for p in net["pins"] if p[0] == idx)
        self.assertAlmostEqual(c["x"] + pin[1], 4.0)
        self.assertAlmostEqual(c["y"] + pin[2], 15.5)

    def test_priority_keeps_power_nets_in_metrics(self):
        board = self.board()
        nets = {n["name"]: n for n in board["nets"]}
        self.assertEqual(set(nets), {"SIG", "GND"})
        self.assertEqual(nets["SIG"]["weight"], 3.0)
        self.assertTrue(nets["SIG"]["priority"])
        self.assertEqual(nets["GND"]["weight"], 1.0)
        self.assertFalse(nets["GND"]["priority"])

    def test_missing_outline_is_an_error(self):
        text = BOARD.replace('(gr_rect (start 10 20) (end 30 40) (layer "Edge.Cuts"))', '')
        with self.assertRaisesRegex(ValueError, "Edge.Cuts"):
            self.board(text)

    def test_modern_and_legacy_lock_syntax(self):
        for token, fixed in (("(locked yes)", True), ("locked", True), ("(locked no)", False)):
            with self.subTest(token=token):
                board = self.board(BOARD.replace('(property "Reference" "R1")',
                                                 f'(property "Reference" "R1") {token}'))
                self.assertIs(board["components"][1]["fixed"], fixed)

    def test_orthogonal_cutout_and_internal_hole_are_obstacles(self):
        edges = ('(gr_poly (pts (xy 10 20) (xy 30 20) (xy 30 33)'
                 ' (xy 25 33) (xy 25 40) (xy 10 40)) (layer "Edge.Cuts"))'
                 '(gr_rect (start 12 22) (end 14 24) (layer "Edge.Cuts"))')
        text = BOARD.replace('(gr_rect (start 10 20) (end 30 40) (layer "Edge.Cuts"))', edges)
        board = self.board(text)
        self.assertEqual(board["source"]["outline_model"], "orthogonal-with-obstacles")
        poses = human_poses(board)
        self.assertTrue(is_legal(board, poses))
        for invalid in ((17.5, 3.5), (3, 17)):
            trial = poses.copy()
            trial[1, :2] = invalid
            self.assertFalse(is_legal(board, trial), invalid)

    def test_unsupported_curved_outline_is_rejected(self):
        text = BOARD.replace('(gr_rect (start 10 20) (end 30 40) (layer "Edge.Cuts"))',
                             '(gr_circle (center 20 30) (end 30 30) (layer "Edge.Cuts"))')
        with self.assertRaisesRegex(ValueError, "Unsupported Edge.Cuts"):
            self.board(text)

    def test_placement_keepout_is_an_obstacle(self):
        zone = ('(zone (layer "B.Cu") (keepout (footprints not_allowed))'
                ' (polygon (pts (xy 23 34) (xy 28 34) (xy 28 38) (xy 23 38))))')
        board = self.board(BOARD[:-1] + zone + ")")
        poses = human_poses(board)
        self.assertTrue(is_legal(board, poses))
        poses[1, :2] = [15.5, 4]
        self.assertFalse(is_legal(board, poses))

    def test_pad_fallback_has_positive_bounds(self):
        text = BOARD.replace('(fp_rect (start -1 -1) (end 1 1) (layer "F.CrtYd"))', '')
        c = next(c for c in self.board(text)["components"] if c["ref"] == "J1")
        self.assertGreater(c["width"], 0)
        self.assertGreater(c["height"], 0)
        self.assertEqual(c["geometry_source"], "pad-bounds")

    def test_fixed_connector_occupancy_clipping_preserves_pin_world_position(self):
        text = BOARD.replace('(at 12 32)', '(at 10.2 32)')
        board = self.board(text)
        idx = next(i for i, c in enumerate(board["components"]) if c["ref"] == "J1")
        c = board["components"][idx]
        self.assertAlmostEqual(c["x"] - c["width"] / 2, 0.0)
        pin = next(p for n in board["nets"] if n["name"] == "SIG"
                   for p in n["pins"] if p[0] == idx)
        self.assertAlmostEqual(c["x"] + pin[1], 0.2)
        self.assertAlmostEqual(c["y"] + pin[2], 8.0)
        self.assertEqual(board["source"]["clipped_fixed_occupancy"][0]["ref"], "J1")
        self.assertEqual(board["source"]["clipped_fixed_occupancy"][0]["original_rect"][2], 2.0)

    def test_explicit_dnp_exclusion_retains_membership_change_record(self):
        text = BOARD.replace('(property "Reference" "R1")',
                             '(property "Reference" "R1") (attr smd dnp)')
        board = self.board(text)
        self.assertEqual(len(board["components"]), 2)
        self.assertEqual(board["source"]["excluded_dnp"], ["R1"])
        changes = board["source"]["net_membership_changes"]
        self.assertEqual(changes["GND"], {"before_pins": 2, "after_pins": 1})
        self.assertEqual(changes["SIG"], {"before_pins": 3, "after_pins": 2})

    def test_anonymous_electrical_pads_are_distinct_and_fixed(self):
        text = BOARD.replace('(property "Reference" "R1")', '(property "Reference" "")')
        board = self.board(text)
        c = next(c for c in board["components"] if c["ref"].startswith("ANONYMOUS_PAD_"))
        self.assertTrue(c["fixed"])


if __name__ == "__main__":
    unittest.main()
