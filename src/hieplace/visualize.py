"""Exact, side-aware placement figures and repeat-seed measurement plots.

The plots show the same rectangle and pin model used by the experiment. Net
rays illustrate connectivity; they are not routed copper or a routing proof.
Every entry point writes both PNG and SVG, sharing the requested file stem.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle

from hieplace.model import extents, pin_positions

_INK = "#223047"
_MUTED = "#637086"
_GRID = "#e7ecf2"
_COLORS = {
    "passive": "#8cb6da",
    "core": "#eead56",
    "connector": "#aa91c6",
    "other": "#c4cdd8",
}
_METHOD_COLORS = ("#68788a", "#c3903c", "#4b81b5", "#25806e", "#a26b99")


def _style() -> dict[str, Any]:
    """Choose an installed CJK face without requiring platform-specific paths."""
    families = {font.name for font in font_manager.fontManager.ttflist}
    preferred = ("Noto Sans CJK JP", "Noto Sans JP", "IPAexGothic")
    family = next((name for name in preferred if name in families), "DejaVu Sans")
    return {
        "font.family": family,
        "font.size": 9,
        "text.color": _INK,
        "axes.labelcolor": _MUTED,
        "xtick.color": _MUTED,
        "ytick.color": _MUTED,
        "axes.edgecolor": "#ccd4df",
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    }


def _caption(japanese: str, english: str, use_japanese: bool) -> str:
    """Keep the figure readable on machines without a Japanese font."""
    return japanese if use_japanese else english


def _save(figure: Figure, output: str | Path) -> None:
    """Save both formats, accepting a stem or a PNG/SVG filename."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(figure)
    for suffix in (".png", ".svg"):
        figure.savefig(output.with_suffix(suffix), dpi=170)
    figure.clear()


def _number(value: Any, *, decimals: int = 1) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{number:,.{decimals}f}" if np.isfinite(number) else "—"


def _validated_poses(board: dict, layouts: dict[str, np.ndarray]) -> OrderedDict:
    if not layouts:
        raise ValueError("at least one layout is required")
    shape = (len(board["components"]), 3)
    result = OrderedDict()
    for name, raw in layouts.items():
        poses = np.asarray(raw, dtype=float)
        if poses.shape != shape or not np.isfinite(poses).all():
            raise ValueError(f"layout {name!r} must have finite shape {shape}")
        if not np.isin(poses[:, 2], (0, 1, 2, 3)).all():
            raise ValueError(f"layout {name!r} has an invalid quarter turn")
        result[name] = poses
    return result


def _limits(board: dict, layouts: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Include violations visibly; use exactly the same extent in every panel."""
    low = np.array([0.0, 0.0])
    high = np.array([board["width"], board["height"]], dtype=float)
    for poses in layouts.values():
        if len(poses):
            half = extents(board, poses) / 2
            low = np.minimum(low, (poses[:, :2] - half).min(axis=0))
            high = np.maximum(high, (poses[:, :2] + half).max(axis=0))
    margin = max(float(np.max(high - low)) * 0.035, 0.4)
    return low - margin, high + margin


def _draw_nets(axis: Any, board: dict, poses: np.ndarray, side: str) -> None:
    """Plot exact transformed pads; star rays are an explicitly labelled proxy."""
    ordinary, priority = [], []
    pin_count = sum(len(net["pins"]) for net in board["nets"])
    for net in board["nets"]:
        important = bool(net.get("priority", False))
        # Dense full-net views hide component placement. Keep all priority nets,
        # and show ordinary nets only when the complete graph remains legible.
        if not important and pin_count > 600:
            continue
        indices = [k for k, (i, _, _) in enumerate(net["pins"])
                   if board["components"][i]["side"] == side]
        if len(indices) < 2:
            continue
        points = pin_positions(net, poses)[indices]
        target = priority if important else ordinary
        if len(points) == 2:
            target.append(points)
        else:
            centre = points.mean(axis=0)
            target.extend(np.stack((point, centre)) for point in points)
    if ordinary:
        axis.add_collection(LineCollection(ordinary, colors="#b6c1ce", linewidths=0.35,
                                           alpha=0.31, zorder=1.5))
    if priority:
        axis.add_collection(LineCollection(priority, colors="#c44a48", linewidths=0.65,
                                           alpha=0.72, zorder=2.1))


def _draw_board(axis: Any, board: dict, poses: np.ndarray, side: str) -> None:
    axis.add_patch(Rectangle((0, 0), board["width"], board["height"],
                             facecolor="#f7f9fc", edgecolor="#566880",
                             linewidth=1.25, zorder=0))
    outline = np.asarray(board.get("outline", []), dtype=float)
    if outline.ndim == 2 and outline.shape[1:] == (2,) and len(outline) >= 3:
        axis.add_patch(Polygon(outline, closed=True, fill=False,
                               edgecolor="#2c775e", linewidth=1.15,
                               linestyle=(0, (4, 2)), zorder=3))
    for x, y, width, height in board.get("obstacles", []):
        axis.add_patch(Rectangle((x - width / 2, y - height / 2), width, height,
                                 facecolor="#e3e8ef", edgecolor="#8c99aa",
                                 linewidth=0.6, hatch="////", zorder=1))
    _draw_nets(axis, board, poses, side)
    sizes = extents(board, poses)
    count = sum(comp["side"] == side for comp in board["components"])
    for index, comp in enumerate(board["components"]):
        if comp["side"] != side:
            continue
        x, y = poses[index, :2]
        width, height = sizes[index]
        fixed = bool(comp.get("fixed", False))
        axis.add_patch(Rectangle((x - width / 2, y - height / 2), width, height,
                                 facecolor=_COLORS.get(comp.get("kind"), _COLORS["other"]),
                                 edgecolor=_INK if fixed else "#5e7188",
                                 linewidth=1.4 if fixed else 0.45, alpha=0.91,
                                 zorder=2))
        # References remain useful for sparse boards. Dense plots retain labels
        # for large bodies and fixed references while leaving tiny bodies clear.
        if count < 100 or min(width, height) > 1.7 or fixed:
            short_ref = str(comp["ref"])
            if len(short_ref) > 12:
                short_ref = short_ref.replace("ANONYMOUS_PAD_", "PAD")
            font_size = 5.4 if min(width, height) > 2.0 else 4.2
            axis.text(x, y, short_ref, ha="center", va="center", fontsize=font_size,
                      color=_INK, clip_on=True, zorder=4)


def render_comparison(
    board: dict,
    layouts: dict[str, np.ndarray],
    metrics: dict[str, dict],
    output: Path,
) -> None:
    """Render ordered methods as columns, populated board sides as rows.

    Metrics are supplied by the experiment rather than recomputed here. They
    apply to the whole board, including both sides. Source body envelopes and
    connector overhang remain visible even when they violate the chosen model.
    """
    layouts = _validated_poses(board, layouts)
    sides = [side for side in ("front", "back")
             if any(comp["side"] == side for comp in board["components"])] or ["front"]
    low, high = _limits(board, layouts)
    aspect = (high[1] - low[1]) / (high[0] - low[0])
    columns = len(layouts)
    width = max(8.5, 3.8 * columns)
    row_height = max(2.5, min(5.8, (width - 1.0) / columns * aspect))
    height = 2.2 + len(sides) * (row_height + 0.25)
    style = _style()
    japanese = style["font.family"] != "DejaVu Sans"
    with rc_context(style):
        figure = Figure(figsize=(width, height))
        axes = figure.subplots(len(sides), columns, squeeze=False)
        figure.subplots_adjust(left=0.055, right=0.985, top=1 - 1.45 / height,
                               bottom=0.65 / height, wspace=0.12, hspace=0.25)
        figure.suptitle(str(board.get("name", "PCB placement")), x=0.055,
                        y=1 - 0.14 / height, ha="left", fontsize=16, fontweight="bold")
        description = _caption(
            f"{len(board['components'])} 部品  ·  {len(board['nets'])} ネット  ·  "
            f"計算領域 {board['width']:.2f} × {board['height']:.2f} mm  ·  同一縮尺・同一接続",
            f"{len(board['components'])} components  ·  {len(board['nets'])} nets  ·  "
            f"model {board['width']:.2f} × {board['height']:.2f} mm  ·  same scale / same connectivity",
            japanese,
        )
        figure.text(0.055, 1 - 0.62 / height, description, color=_MUTED, fontsize=9)
        for column, (method, poses) in enumerate(layouts.items()):
            info = metrics.get(method, {})
            method_title = _method_label(method, japanese)
            if method.lower() == "human" and board.get("source", {}).get("type") == "synthetic":
                method_title = _caption("設計した基準配置", "Designed reference", japanese)
            weighted_label = _caption("重み付き HPWL", "wHPWL", japanese)
            title = f"{method_title}\n{weighted_label} {_number(info.get('weighted_hpwl'))} mm"
            overlap_label = _caption("重なり", "overlap", japanese)
            outside_label = _caption("境界違反", "outside", japanese)
            issues = (f"HPWL {_number(info.get('hpwl'))}  ·  "
                      f"{overlap_label} {_number(info.get('overlap_pairs'), decimals=0)}  ·  "
                      f"{outside_label} {_number(info.get('boundary_violations'), decimals=0)}")
            for row, side in enumerate(sides):
                axis = axes[row, column]
                _draw_board(axis, board, poses, side)
                axis.set_xlim(low[0], high[0])
                axis.set_ylim(low[1], high[1])
                axis.set_aspect("equal", adjustable="box")
                axis.tick_params(labelsize=7, length=2)
                axis.grid(color=_GRID, linewidth=0.35, alpha=0.6)
                axis.set_axisbelow(True)
                axis.spines[["top", "right"]].set_visible(False)
                if column == 0:
                    side_label = _caption("表面" if side == "front" else "裏面", side.upper(), japanese)
                    axis.set_ylabel(f"{side_label}  ·  y (mm)", fontsize=8)
                else:
                    axis.tick_params(labelleft=False)
                if row == len(sides) - 1:
                    axis.set_xlabel("x (mm)", fontsize=8)
                if row == 0:
                    axis.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=23)
                    axis.text(0, 1.015, issues, transform=axis.transAxes,
                              fontsize=7.1, color=_MUTED, va="bottom")
        legend_names = (("core", "主 IC", "Core IC"), ("passive", "受動部品", "Passive"),
                        ("connector", "接続部品", "Connector"), ("other", "その他", "Other"))
        handles = [Patch(facecolor=_COLORS[kind], edgecolor="#65748a",
                         label=_caption(ja, en, japanese)) for kind, ja, en in legend_names]
        handles.extend((Patch(facecolor="white", edgecolor=_INK, linewidth=1.5,
                              label=_caption("固定部品", "Fixed body", japanese)),
                        Line2D([], [], color="#c44a48", linewidth=1,
                               label=_caption("重要ネット", "Priority net", japanese))))
        figure.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 1 - 0.64 / height),
                      frameon=False, ncol=6, fontsize=8, handlelength=1.5, columnspacing=1.4)
        note = _caption(
            "線は接続関係の模式表示（多端子ネットは星形）で、配線結果ではありません。表示面の端子のみを描画しています。\n"
            "指標は両面を含む基板全体。部品は読み込んだ外接矩形。緑破線：入力外形（近似を含む）、実線：計算領域。",
            "Net lines are connectivity proxies (multi-pin nets: star); not routed copper. "
            "Only pins on the displayed side are drawn.\n"
            "Metrics cover the full board; rectangles are imported body envelopes. "
            "Green dashed line: supplied outline (possibly approximated); solid border: optimization bounds.",
            japanese,
        )
        figure.text(0.055, 0.06 / height, note, fontsize=7.5, color=_MUTED, va="bottom")
        _save(figure, output)


def _method_label(method: str, japanese: bool = False) -> str:
    aliases = {
        "human": "Human", "random": "Random legal", "random_legal": "Random legal",
        "flat": "Flat refinement", "flat_refinement": "Flat refinement",
        "hierarchical": "Hierarchical",
    }
    english = aliases.get(method.lower(), method)
    translated = {"Human": "人手による配置", "Random legal": "ランダム初期配置",
                  "Flat refinement": "一段階の最適化", "Hierarchical": "階層的な最適化",
                  "Flat time-matched": "同時間の局所探索", "Flat equal-trials": "同試行数の局所探索",
                  "Hierarchy MP stage": "階層配置と数理最適化", "Designed reference": "設計した基準配置",
                  "Direct MILP": "直接的な混合整数最適化"}
    return translated.get(english, english) if japanese else english


def render_summary(rows: list[dict], output: Path) -> None:
    """Plot every seed and its within-board/method median, keeping illegal runs.

    Human layout time is unmeasured, so it is never plotted as zero runtime.
    Human geometry repeated across seeds is shown once when values coincide.
    """
    if not rows:
        raise ValueError("summary requires at least one measurement row")
    boards = list(dict.fromkeys(str(row["board"]) for row in rows))
    methods = list(dict.fromkeys(str(row["method"]) for row in rows))
    colors = {name: _METHOD_COLORS[index % len(_METHOD_COLORS)]
              for index, name in enumerate(methods)}
    style = _style()
    japanese = style["font.family"] != "DejaVu Sans"
    with rc_context(style):
        height = 1.7 + 3.1 * len(boards)
        figure = Figure(figsize=(13.8, height))
        axes = figure.subplots(len(boards), 2, squeeze=False)
        figure.subplots_adjust(left=0.075, right=0.97, top=1 - 1.15 / height,
                               bottom=0.75 / height, wspace=0.23, hspace=0.65)
        figure.suptitle(_caption("乱数種を変えた配置比較", "Placement comparison across repeated seeds", japanese), x=0.075,
                        y=1 - 0.16 / height, ha="left", fontsize=16, fontweight="bold")
        figure.text(0.075, 1 - 0.62 / height,
                    _caption("各点：個別試行  ·  横線：中央値  ·  小さいほど良好",
                             "Points: individual runs  ·  horizontal marks: median  ·  lower is better", japanese),
                    color=_MUTED, fontsize=10)
        for board_index, board_name in enumerate(boards):
            board_rows = [row for row in rows if str(row["board"]) == board_name]
            methods = [method for method in ("Human", "Designed reference", "Random legal",
                       "Flat time-matched", "Hierarchical", "Flat equal-trials", "Direct MILP")
                       if any(row["method"] == method for row in board_rows)]
            methods.extend(method for method in dict.fromkeys(row["method"] for row in board_rows)
                           if method not in methods)
            for metric_index, (key, label) in enumerate(
                (("weighted_hpwl", "Weighted HPWL (mm)"), ("runtime_s", "Measured runtime (s)"))
            ):
                axis = axes[board_index, metric_index]
                for method_index, method in enumerate(methods):
                    subset = [row for row in board_rows if str(row["method"]) == method]
                    is_human = method in ("Human", "Designed reference")
                    if key == "runtime_s" and is_human:
                        axis.text(method_index, 0.03, _caption("未計測", "unmeasured", japanese), rotation=0, fontsize=8,
                                  color=_MUTED, ha="center", transform=axis.get_xaxis_transform())
                        continue
                    values = []
                    legal = []
                    for row in subset:
                        value = row.get(key)
                        if value is None or not np.isfinite(float(value)):
                            continue
                        numeric = float(value)
                        if is_human and numeric in values:
                            continue
                        values.append(numeric)
                        legal.append(bool(row.get("legal", True)))
                    if not values:
                        continue
                    points = np.asarray(values)
                    offsets = np.linspace(-0.11, 0.11, len(points)) if len(points) > 1 else [0]
                    for offset, value, valid in zip(offsets, points, legal, strict=True):
                        axis.scatter(method_index + offset, value, s=27,
                                     color=colors[method] if valid else "#bf4545",
                                     marker="o" if valid else "x", alpha=0.75, zorder=3)
                    median = float(np.median(points))
                    axis.plot([method_index - 0.22, method_index + 0.22], [median, median],
                              color=colors[method], linewidth=2.4, zorder=4)
                    axis.annotate(_number(median, decimals=2 if key == "runtime_s" else 1),
                                  (method_index, float(points.max())), xytext=(0, 7),
                                  textcoords="offset points", fontsize=8, ha="center",
                                  color=colors[method])
                axis.set_title(board_name, fontsize=10.5, loc="left", fontweight="bold")
                if japanese:
                    label = "重み付き HPWL (mm)" if key == "weighted_hpwl" else "計測時間（秒）"
                axis.set_ylabel(label, fontsize=9)
                axis.set_xticks(range(len(methods)), [_method_label(method, japanese) for method in methods],
                                fontsize=8, rotation=8)
                axis.set_xlim(-0.5, len(methods) - 0.5)
                axis.set_ylim(bottom=0)
                axis.margins(y=0.22)
                axis.grid(axis="y", color=_GRID, linewidth=0.7)
                axis.spines[["top", "right"]].set_visible(False)
                axis.tick_params(axis="y", labelsize=8)
        note = _caption(
            "赤×：宣言した矩形制約に違反した試行（除外せず表示）。\n"
            "人手配置は乱数種間で同一なら一値のみ表示。人手の設計時間は未計測。計時範囲は実験報告をご確認ください。",
            "Red ×: the run failed the declared rectangle-legality check; it remains in the plot.\n"
            "Human placement appears once when identical across seeds. Human design time is unmeasured. "
            "Time scope is defined in the experiment report.", japanese,
        )
        figure.text(0.075, 0.12 / height, note, fontsize=8, color=_MUTED)
        _save(figure, output)
