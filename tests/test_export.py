"""Exercise actual KiCad round trips; no mocked success receipts."""

from collections import defaultdict
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from hieplace.kicad_export import export_board
from hieplace.model import human_poses, pin_positions


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data/sources/pmod-i3c-sensor-board/pmod-i3c-sensor-board.kicad_pcb"
BOARD = ROOT / "data/boards/pmod-i3c-sensor-board.json"


@pytest.fixture(scope="module")
def pcbnew_python():
    interpreter = os.environ.get("KICAD_PYTHON", "/usr/bin/python3")
    try:
        probe = subprocess.run([interpreter, "-c", "import pcbnew"], capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        pytest.skip(f"KiCad pcbnew interpreter is unavailable: {exc}")
    if probe.returncode:
        pytest.skip(f"KiCad pcbnew is not installed in {interpreter}")
    return interpreter


@pytest.fixture
def board():
    return json.loads(BOARD.read_text())


def inspect_pcb(path, interpreter):
    program = '''import pcbnew,json,sys
b=pcbnew.LoadBoard(sys.argv[1]); fs=[]
for f in b.GetFootprints():
 fs.append({"uuid":f.m_Uuid.AsString(),"ref":f.GetReference(),"layer":f.GetLayerName(),"angle":f.GetOrientationDegrees(),"anchor":[pcbnew.ToMM(f.GetPosition().x),pcbnew.ToMM(f.GetPosition().y)],"pads":[[p.GetNumber(),p.GetNetname(),pcbnew.ToMM(p.GetPosition().x),pcbnew.ToMM(p.GetPosition().y)] for p in f.Pads()]})
print(json.dumps({"footprints":fs,"tracks":len(list(b.GetTracks())),"zones":len(list(b.Zones()))}))
'''
    result = subprocess.run([interpreter, "-c", program, str(path)], check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def test_real_export_preserves_identities_and_transformed_pad_positions(tmp_path, board, pcbnew_python):
    poses = human_poses(board)
    # Cover 0/90/180/270 turns and both sides, with changed anchor-center offsets.
    for index, component in enumerate(board["components"]):
        if not component["fixed"]:
            poses[index] = [3.0 + index % 12 * 2.0, 3.0 + index % 7 * 2.0, index % 4]
    before_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    before = inspect_pcb(SOURCE, pcbnew_python)
    output = tmp_path / "placed.kicad_pcb"
    receipt = export_board(board, poses, SOURCE, output, pcbnew_python=pcbnew_python)
    after = inspect_pcb(output, pcbnew_python)
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == before_hash
    assert receipt["source_sha256"] == before_hash
    assert after["tracks"] == 0
    assert after["zones"] == 0
    assert before["tracks"] > 0 and before["zones"] > 0
    assert len(after["footprints"]) == len(before["footprints"]) == 96
    old = {f["uuid"]: f for f in before["footprints"]}
    new = {f["uuid"]: f for f in after["footprints"]}
    assert old.keys() == new.keys()
    assert all(old[uid]["layer"] == new[uid]["layer"] for uid in old)
    included_refs = {c["ref"] for c in board["components"]}
    fixed_refs = {c["ref"] for c in board["components"] if c["fixed"]}
    for uid, footprint in old.items():
        if footprint["ref"] in fixed_refs or footprint["ref"] not in included_refs:
            assert new[uid]["anchor"] == footprint["anchor"]
            assert new[uid]["angle"] == footprint["angle"]
    ox, oy = board["source"]["coordinate_origin_raw"]
    expected = defaultdict(list)
    actual = defaultdict(list)
    for net in board["nets"]:
        for pin, world in zip(net["pins"], pin_positions(net, poses)):
            ref = board["components"][pin[0]]["ref"]
            if ref.startswith("ANONYMOUS_PAD_"):
                ref = ""
            expected[ref, net["name"]].append(tuple(world))
    excluded = set(board["source"]["excluded_dnp"])
    for footprint in after["footprints"]:
        if footprint["ref"] in excluded:
            continue
        for _, net, x, y in footprint["pads"]:
            if net:
                actual[footprint["ref"], net].append((x - ox, oy - y))
    assert expected.keys() == actual.keys()
    def sortkey(point):
        return round(point[0], 6), round(point[1], 6)
    for key in expected:
        assert len(actual[key]) == len(expected[key])
        for observed, wanted in zip(sorted(actual[key], key=sortkey), sorted(expected[key], key=sortkey)):
            assert math.dist(observed, wanted) <= 2e-6, key


def test_missing_pcbnew_interpreter_is_explicit(tmp_path, board):
    with pytest.raises(RuntimeError, match="KiCad|pcbnew"):
        export_board(board, human_poses(board), SOURCE, tmp_path / "out.kicad_pcb",
                     pcbnew_python=str(tmp_path / "not-installed"))


def test_rejects_overwriting_original(board):
    with pytest.raises(ValueError, match="source|original"):
        export_board(board, human_poses(board), SOURCE, SOURCE)


def test_rejects_fixed_motion_before_creating_output(tmp_path, board):
    poses = human_poses(board)
    index = next(i for i, c in enumerate(board["components"]) if c["fixed"])
    poses[index, 0] += 0.1
    output = tmp_path / "bad.kicad_pcb"
    with pytest.raises(ValueError, match="fixed"):
        export_board(board, poses, SOURCE, output)
    assert not output.exists()


def test_native_export_rejects_moving_a_lock_missing_from_saved_model(tmp_path, board, pcbnew_python):
    index = next(i for i, c in enumerate(board["components"]) if c["ref"] == "U4")
    assert board["components"][index]["fixed"]
    board["components"][index]["fixed"] = False
    poses = human_poses(board)
    poses[index, 0] += 1.
    output = tmp_path / "stale.kicad_pcb"
    with pytest.raises(RuntimeError, match="Cannot move KiCad-locked footprint U4"):
        export_board(board, poses, SOURCE, output, pcbnew_python=pcbnew_python)
    assert not output.exists()


def test_rejects_wrong_source_identity(tmp_path, board):
    changed = copy.deepcopy(board)
    changed["source"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checksum|SHA"):
        export_board(changed, human_poses(board), SOURCE, tmp_path / "bad.kicad_pcb")


@pytest.mark.parametrize("invalid", [np.zeros((1, 3)), [[math.nan, 0, 0]] * 83, [[0, 0, 1.5]] * 83])
def test_rejects_invalid_poses(tmp_path, board, invalid):
    with pytest.raises(ValueError, match="pose|rotation"):
        export_board(board, invalid, SOURCE, tmp_path / "bad.kicad_pcb")
