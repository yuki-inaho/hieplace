"""Command-line entry points for board placement and experiment reproduction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import __version__


def _place(args: argparse.Namespace) -> dict:
    from .board_workflow import place_board

    return place_board(args.input, args.out, seed=args.seed, initial=args.initial,
                       clearance=args.clearance, time_limit=args.time_limit,
                       iterations=args.iterations)


def _export_board(args: argparse.Namespace) -> dict:
    from .board_workflow import export_placement

    return export_placement(args.placement, args.source, args.out, args.pcbnew_python)


def _benchmark(args: argparse.Namespace) -> dict:
    from .benchmark import run_experiment

    return run_experiment(args.config, args.out, seeds=args.seeds, boards=args.boards)


def _verify(args: argparse.Namespace) -> dict:
    from .benchmark import verify_results
    from ._json import write_json

    result = verify_results(args.results)
    write_json(args.results / "verification.json", result)
    return result


def _replay(args: argparse.Namespace) -> dict:
    from .benchmark import replay_flat

    return replay_flat(args.results, args.board, args.seed)


def _report(args: argparse.Namespace) -> dict:
    from .report import create_report

    return {"report": str(create_report(args.results))}


def _export(args: argparse.Namespace) -> list[dict]:
    from ._json import write_json
    from .kicad_export import export_board
    from .model import load_json

    config = json.loads((args.results / "effective_config.json").read_text(encoding="utf-8"))
    manifest = json.loads((args.root / "data/manifest.json").read_text(encoding="utf-8"))
    seed = config["figure_seed"]
    entries = []
    for item in manifest["boards"]:
        name = item["name"]
        if name not in config["boards"]:
            continue
        board = load_json(args.results / "inputs" / f"{name}.json")
        run = json.loads((args.results / "runs" / f"{name}_seed{seed}.json").read_text(encoding="utf-8"))
        source = args.root / item["local_directory"] / item["pcb"]
        for label, key in (("random", "random"), ("optimized", "hierarchical"),
                           ("flat_matched", "flat_time_matched")):
            if run[key] is None:
                continue
            output = args.results / "kicad" / f"{name}_{label}.kicad_pcb"
            receipt = export_board(board, run[key]["poses"], source, output, args.pcbnew_python)
            write_json(output.with_suffix(".receipt.json"), receipt)
            entries.append(receipt)
    return entries


def _pack(args: argparse.Namespace) -> dict:
    from .archive import DEFAULT_ARCHIVE, pack_project

    return pack_project(args.root, args.output or DEFAULT_ARCHIVE)


def _unpack(args: argparse.Namespace) -> dict:
    from .archive import unpack_archive

    return unpack_archive(args.archive, args.destination)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hieplace", description="Hierarchical PCB placement")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    place = commands.add_parser("place", help="Optimize a KiCad PCB or normalized board JSON")
    place.add_argument("input", type=Path, help="Input .kicad_pcb or .json")
    place.add_argument("--out", type=Path, required=True, help="Output placement JSON")
    place.add_argument("--initial", choices=("random", "source"), default="random",
                       help="Start from a seeded random layout or the input coordinates")
    place.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    place.add_argument("--clearance", type=float, default=0, help="Extra clearance in mm (default: 0)")
    place.add_argument("--time-limit", type=float, default=5, help="MILP time limit in s (default: 5)")
    place.add_argument("--iterations", type=int, default=20000,
                       help="Native refinement iterations (default: 20000)")
    place.set_defaults(handler=_place)

    export_board = commands.add_parser("export-board", help="Write a single placement to KiCad")
    export_board.add_argument("placement", type=Path, help="Placement JSON from hieplace place")
    export_board.add_argument("source", type=Path, help="Original .kicad_pcb used for placement")
    export_board.add_argument("--out", type=Path, required=True, help="Output .kicad_pcb")
    export_board.add_argument("--pcbnew-python", default="/usr/bin/python3")
    export_board.set_defaults(handler=_export_board)

    bench = commands.add_parser("benchmark", help="Run the configured comparison experiment")
    bench.add_argument("--config", type=Path, default=Path("experiments.toml"))
    bench.add_argument("--out", type=Path, default=Path("results"))
    bench.add_argument("--seeds", type=int, nargs="+")
    bench.add_argument("--boards", nargs="+")
    bench.set_defaults(handler=_benchmark)

    for name, help_text, handler in (
        ("verify", "Recompute all saved measurements", _verify),
        ("report", "Build the self-contained report", _report),
        ("export", "Export all real-board representative placements", _export),
        ("replay", "Replay a saved equal-time native workload", _replay),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--results", type=Path, default=Path("results"))
        sub.set_defaults(handler=handler)
        if name == "export":
            sub.add_argument("--pcbnew-python", default="/usr/bin/python3")
            sub.add_argument("--root", type=Path, default=Path("."))
        elif name == "replay":
            sub.add_argument("--board", required=True)
            sub.add_argument("--seed", type=int, required=True)

    pack = commands.add_parser("pack", help="Package source, data, evidence and results as tar.zst")
    pack.add_argument("--root", type=Path, default=Path("."))
    pack.add_argument("--output", type=Path, help="Archive path (default: dist/hieplace.tar.zst)")
    pack.set_defaults(handler=_pack)

    unpack = commands.add_parser("unpack", help="Verify and unpack a tar.zst into a new directory")
    unpack.add_argument("archive", type=Path)
    unpack.add_argument("destination", type=Path)
    unpack.set_defaults(handler=_unpack)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    try:
        result = args.handler(args)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"hieplace: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
