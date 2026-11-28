"""Exercise single-board placement through the public CLI."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from hieplace.cli import main
from hieplace.model import is_legal, make_synthetic, weighted_hpwl


def test_place_writes_legal_result_with_normalized_board(tmp_path, capsys):
    source = tmp_path / "board.json"
    output = tmp_path / "placement.json"
    board = make_synthetic()
    source.write_text(json.dumps(board), encoding="utf-8")

    main(["place", str(source), "--out", str(output), "--seed", "11",
          "--time-limit", "0.1", "--iterations", "100"])
    result = json.loads(output.read_text(encoding="utf-8"))
    summary = json.loads(capsys.readouterr().out)
    poses = np.asarray(result["poses"])
    assert result["board"] == board
    assert summary["output"] == str(output)
    assert result["seed"] == 11
    assert is_legal(board, poses)
    assert result["cost_after"] == pytest.approx(weighted_hpwl(board, poses))
    assert result["cost_after"] <= result["cost_before"] + 1e-6
    assert json.loads(source.read_text(encoding="utf-8")) == board


def test_place_refuses_to_overwrite_input(tmp_path, capsys):
    source = tmp_path / "board.json"
    source.write_text(json.dumps(make_synthetic()), encoding="utf-8")
    before = source.read_bytes()

    with pytest.raises(SystemExit) as error:
        main(["place", str(source), "--out", str(source)])
    assert error.value.code == 1
    assert "output must differ" in capsys.readouterr().err
    assert source.read_bytes() == before


def test_export_board_uses_original_pcb(tmp_path, capsys):
    source = Path(__file__).resolve().parents[1] / (
        "data/sources/pmod-i3c-sensor-board/pmod-i3c-sensor-board.kicad_pcb"
    )
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    placement = tmp_path / "placement.json"
    output = tmp_path / "placed.kicad_pcb"
    main(["place", str(source), "--out", str(placement), "--initial", "source",
          "--time-limit", "0.1", "--iterations", "100"])
    capsys.readouterr()

    other_source = tmp_path / "different.kicad_pcb"
    other_source.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(SystemExit) as error:
        main(["export-board", str(placement), str(other_source), "--out", str(output)])
    assert error.value.code == 1
    assert "checksum differs" in capsys.readouterr().err
    assert not output.exists()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
