"""Self-contained Japanese report generated only from retained measurements."""

from __future__ import annotations

import base64
from collections import defaultdict
import html
import json
from pathlib import Path
import statistics


def summarize(rows: list[dict]) -> list[dict]:
    results = []
    for name in dict.fromkeys(row["board"] for row in rows):
        grouped = defaultdict(list)
        for row in rows:
            if row["board"] == name:
                grouped[row["method"]].append(row)
        baseline = (grouped["Human"] or grouped["Designed reference"])[0]
        runs = grouped["Hierarchical"]
        random = {row["seed"]: row for row in grouped["Random legal"]}
        def median(method, key):
            return statistics.median(row[key] for row in grouped[method])
        results.append({"board": name, "components": baseline["component_count"],
                        "baseline_name": baseline["method"], "human": baseline["weighted_hpwl"],
                        "random_median": median("Random legal", "weighted_hpwl"),
                        "hierarchical_median": median("Hierarchical", "weighted_hpwl"),
                        "hierarchical_min": min(r["weighted_hpwl"] for r in runs),
                        "hierarchical_max": max(r["weighted_hpwl"] for r in runs),
                        "flat_matched_median": median("Flat time-matched", "weighted_hpwl"),
                        "flat_trials_median": median("Flat equal-trials", "weighted_hpwl"),
                        "paired_reduction_percent": statistics.median(
                            100 * (1 - row["weighted_hpwl"] / random[row["seed"]]["weighted_hpwl"])
                            for row in runs),
                        "versus_human_percent": 100 * (median("Hierarchical", "weighted_hpwl")
                                                       / baseline["weighted_hpwl"] - 1),
                        "runtime_median_s": median("Hierarchical", "runtime_s"),
                        "human_crossings": baseline["priority_crossings_2d"],
                        "hierarchical_crossings": median("Hierarchical", "priority_crossings_2d"),
                        "human_misalignment": baseline["misaligned_pairs_grid"],
                        "hierarchical_misalignment": median("Hierarchical", "misaligned_pairs_grid"),
                        "successful_runs": sum(row["legal"] for row in runs), "run_count": len(runs)})
    return results


def _milp_comparison(output: Path, runs: list[dict]) -> str:
    rows = []
    for item in runs:
        run = json.loads((output / item["path"]).read_text(encoding="utf-8"))
        comparison = run["hierarchical"]["stages"].get("mp_ablation")
        if comparison is None:
            continue
        for key, label in (("reduced", "分離方向の固定あり"), ("full", "分離方向の固定なし")):
            result = comparison[key]
            objective = f"{result['objective']:.3f}" if result["success"] else "候補なし"
            gap = result.get("mip_gap")
            gap_text = f"{gap:.1%}" if gap is not None else "—"
            rows.append(f"<tr><th>{item['seed']}</th><td>{label}</td>"
                        f"<td>{result['binary_variables']}</td><td>{result['runtime_s']:.3f}</td>"
                        f"<td>{objective}</td><td>{result['status']}</td><td>{gap_text}</td></tr>")
    if not rows:
        return ""
    return ("<section><h2>2モジュールの MILP 比較</h2>"
            "<p>同じ合法シード、モジュール範囲、結合、制限時間と相対ギャップを使い、"
            "分離方向の固定だけを切り替えました。表はこの合成基板での観測です。</p>"
            "<table><thead><tr><th>seed</th><th>設定</th><th>二値変数</th><th>秒</th>"
            "<th>重み付き HPWL</th><th>終了コード</th><th>相対ギャップ</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></section>")


def create_report(output: Path) -> Path:
    output = Path(output)
    rows = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    receipt = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
    verified = json.loads((output / "verification.json").read_text(encoding="utf-8"))
    config = receipt["effective_config"]
    summary = summarize(rows)
    comparison = _milp_comparison(output, receipt["runs"])
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def image(name, alt):
        encoded = base64.b64encode((output / "figures" / name).read_bytes()).decode("ascii")
        return f'<img loading="lazy" src="data:image/png;base64,{encoded}" alt="{html.escape(alt)}">'

    table_rows = []
    proxy_rows = []
    for row in summary:
        table_rows.append(f'''<tr><th>{html.escape(row['board'])}<small>{row['components']} 部品</small></th>
          <td>{row['human']:,.2f}</td><td>{row['random_median']:,.2f}</td>
          <td>{row['flat_matched_median']:,.2f}</td><td class="emphasis">{row['hierarchical_median']:,.2f}</td>
          <td>{row['paired_reduction_percent']:.1f}%</td><td>{row['versus_human_percent']:+.1f}%</td>
          <td>{row['runtime_median_s']:.3f} 秒</td></tr>''')
        proxy_rows.append(f'''<tr><th>{html.escape(row['board'])}</th><td>{row['human_crossings']}</td>
          <td>{row['hierarchical_crossings']:g}</td><td>{row['human_misalignment']}</td>
          <td>{row['hierarchical_misalignment']:g}</td></tr>''')
    source_links = []
    for row in summary:
        board = json.loads((output / "inputs" / f"{row['board']}.json").read_text())
        upstream = board.get("source", {}).get("upstream")
        if upstream:
            repository = upstream["repository"]
            if not repository.startswith("https://"):
                repository = "https://github.com/" + repository
            source_links.append(f'<li><a href="{html.escape(repository)}">{html.escape(row["board"])}</a>: '
                                f'<code>{html.escape(upstream["commit"])}</code> / Apache-2.0</li>')
    figures = "".join(f'<section><h2>{html.escape(row["board"])} の配置比較</h2>'
                      f'<p>固定した代表試行 seed={config["figure_seed"]}。成績が最良の試行を選んだ画像ではありません。'
                      '左から基準配置、合法なランダム配置、同時間の局所探索、階層配置です。</p>'
                      + image(f'{row["board"]}_comparison.png', row["board"] + ' placement comparison')
                      + '</section>' for row in summary)
    body = f'''<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>HiePlace 独立実装・配置比較</title>
<style>
:root{{--ink:#1e2f45;--muted:#5e6b7c;--line:#dce3eb;--accent:#22786c;--paper:#f3f6fa}}
*{{box-sizing:border-box}}body{{margin:0;color:var(--ink);font:15px/1.85 system-ui,"Noto Sans CJK JP",sans-serif;background:var(--paper)}}
main{{max-width:1440px;margin:auto;padding:34px}}header,section{{background:white;padding:30px 34px;border:1px solid var(--line);border-radius:12px;margin-bottom:24px}}
header{{border-top:6px solid var(--accent)}}h1{{font-size:32px;line-height:1.4;margin:.35em 0}}h2{{font-size:23px;margin-top:0}}h3{{font-size:18px}}
.eyebrow{{color:var(--accent);font-weight:700;letter-spacing:.08em}}.lead{{font-size:18px}}.note{{background:#f3f6fa;padding:16px 20px;border-left:4px solid #6389ab}}
.table{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:13px 11px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}}th:first-child{{text-align:left}}thead{{background:#f0f4f8}}small{{display:block;color:var(--muted);font-weight:400}}.emphasis{{font-weight:750;color:#17685e}}
img{{display:block;width:100%;height:auto;border:1px solid var(--line);margin:16px 0}}a{{color:#126b91}}code,pre{{font-family:ui-monospace,monospace;background:#f0f4f8}}pre{{padding:18px;overflow:auto;line-height:1.6}}li{{margin:.3em 0}}.muted{{color:var(--muted)}}
@media(max-width:750px){{main{{padding:12px}}header,section{{padding:20px}}h1{{font-size:25px}}}}@media print{{body{{background:white}}main{{padding:0}}section,header{{break-inside:avoid;border-radius:0}}img{{max-height:230mm;object-fit:contain}}}}
</style><main><header><div class="eyebrow">PYTHON + RUST / PyO3 · REPRODUCIBLE EXPERIMENT</div>
<h1>公開基板による階層配置の独立実装と比較</h1>
<p class="lead">{len(summary)} 基板で、人手・基準配置、ランダム配置、局所探索、階層配置を比較しました。</p>
<p>論文の主要な構成に対応する処理を実装していますが、原著の非公開産業基板・設定・C++/Gurobi環境を使った追試ではありません。原著の 7.7 倍・66% 改善と同等の結果を達成したという主張は行いません。</p>
<p class="muted">各基板 {len(config['seeds'])} 試行 / 乱数の種 {config['seeds']} / 座標単位 mm / 配線長は端子から計算 / 原データ・設定・全試行を同梱</p></header>
<section><h2>結果の要約</h2><p>配線長の評価値は小さいほど良い値です。階層配置がすべての基板・指標で優れるわけではありません。人手配置との比較ではコネクタ等の固定位置、端子、ネット、部品寸法、表裏の所属を一致させています。</p>
<div class="table"><table><thead><tr><th>基板</th><th>人手／基準</th><th>ランダム</th><th>同時間の局所探索</th><th>階層配置</th><th>対ランダム削減</th><th>対人手／基準差</th><th>階層処理時間</th></tr></thead><tbody>{''.join(table_rows)}</tbody></table></div>
<p class="muted">値は重み付き HPWL（mm）の中央値。人手／基準は固定の一配置です。削減率は同じ種の試行を対応させた 100×(1−階層/ランダム) の中央値、人手差は階層中央値/基準−1 で、負は改善です。処理時間は読込・ランダム生成・描画を除き、階層化から整列までを含みます。</p>
<p class="note">保存した {verified['rows_checked']} 行の評価値を座標から再計算し、差分の最大値は {verified['maximum_metric_error']:g}、合法な行は {verified['legal_rows']}/{verified['rows_checked']} でした。「合法」は本実装の長方形占有・基板境界・固定位置の条件を満たす意味です。</p>
{image('benchmark_summary.png','全試行の評価値と処理時間')}
</section>{comparison}{figures}
<section><h2>配線の交差と整列も併記</h2><p>直線で描いた優先ネットの交差数と、8 mm 格子内の同寸法部品の非整列対数を代理指標として計測しています。実際の配線完了率、配線層数、信号品質、製造性を意味する値ではありません。</p>
<div class="table"><table><thead><tr><th>基板</th><th>人手／基準の交差</th><th>階層配置の交差</th><th>人手／基準の非整列</th><th>階層配置の非整列</th></tr></thead><tbody>{''.join(proxy_rows)}</tbody></table></div>
<p>配線長が短くても、交差や整列が悪化し得ます。論文の配線容易性に関する主張をこの評価値だけから再現したとは判定していません。</p></section>
<section><h2>実装した処理と原著との差</h2><table><thead><tr><th>処理</th><th style="text-align:left">本実装</th></tr></thead><tbody>
<tr><th>グループ化</th><td style="text-align:left;white-space:normal">同じ寸法・同じ面・接続関係で最大4個をまとめ、行／列を試し、置けなければ分割します。</td></tr>
<tr><th>優先配置</th><td style="text-align:left;white-space:normal">端子 HPWL を用いた0.1 mm刻みの0/1ナップサック。第一列の選択数と実配置数を別々に記録します。</td></tr>
<tr><th>連続緩和</th><td style="text-align:left;white-space:normal">円によるモジュール近似とSLSQP。単位依存を避ける無次元化、特異点対策を明示した独立仕様です。</td></tr>
<tr><th>数理最適化</th><td style="text-align:left;white-space:normal">SciPy/HiGHSで端子単位の重み付きHPWLを最小化します。複数モジュールは領域と主部品の移動幅を制約し、近い {config['free_pair_limit']} 対で分離方向を探索します。</td></tr>
<tr><th>Rustの局所改善</th><td style="text-align:left;white-space:normal">PyO3で呼び出す合法配置の焼きなまし法。優先配置・結合グループは一時固定します。原著にはない追加処理として記録します。</td></tr>
<tr><th>整列</th><td style="text-align:left;white-space:normal">重なりを戻せる貪欲な位置調整。直前の配線長から最大1%の増加を許し、初期ランダム配置以下を保ちます。</td></tr>
</tbody></table><p>HiGHSの終了判定は相対ギャップ1%を許容します。直接MPの対照には初期角度と+90°の二候補という制限があり、Rust局所探索の四回転と探索領域が異なります。</p></section>
<section><h2>比較条件と再現範囲</h2><ul>
<li>主実験の追加間隔は {config['clearance_mm']} mm。部品には原則としてKiCadの占有外形を使い、その既存の余裕を含みます。</li>
<li>明示されたDNPだけを非実装として除外します。固定コネクタの張り出しは基板内の占有領域を判定し、元の形状と全端子座標を保持します。</li>
<li>表裏の所属は固定した二面モデルです。貫通部品の反対面障害物、keepout、熱、差動信号、電源ループなどを完全にはモデル化していません。</li>
<li>主部品への接続に基づく推定優先ネットを重み3、他を1とし、電源・接地ネットも全ネットのHPWLへ含めます。</li>
<li>単純局所探索と階層法の Rust 探索には {config['local_iterations']:,} 回を割り当てます。固定マスクで可動部品がなくなる場合は実反復数が 0 になります。同時間対照は最後のバッチ分だけ超過し得ます。実反復数と乱数の種を保存します。</li>
<li>合成基板は人手による実製品ではありません。最初の基準形状の重なりをテストで検出して修正し、旧測定は evidence/superseded に残しました。</li>
<li>本比較は選択した基板での探索的実験です。試行は同じ設計の乱数種を変えて行っています。</li>
</ul></section>
<section><h2>再実行</h2><p>Python 3.12、uv、Rust 1.85.1、just を用意した環境で、展開したプロジェクトの直下から実行します。</p>
<pre>just sync
just test
just data
just benchmark
just verify
just report
just export
just pack</pre>
<p>KiCad書き出しだけはpcbnewが利用可能なPythonが必要です。出力は配線・ビア・ゾーンを除いた配置確認用の基板で、全元フットプリントを保持します。製造用設計規則検証は実施していません。</p>
<p>設定正本: <code>experiments.toml</code>。入力正本: <code>data/manifest.json</code>。評価値正本: <code>results/metrics.json</code> / <code>metrics.csv</code>。判断の履歴: <code>docs/adr/</code>。要件の達成状況: <code>docs/SSOT.md</code>。</p></section>
<section><h2>出典・測定根拠</h2><ul>{''.join(source_links)}
<li><a href="https://www.cse.cuhk.edu.hk/~byu/papers/J156-TCAD2026-HiePlace.pdf">Li et al., HiePlace: Efficient Hierarchical PCB Placement</a>, IEEE TCAD 45(1), pp.428–440, DOI 10.1109/TCAD.2025.3580511。</li>
<li><a href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html">SciPy milp公式仕様</a>、<a href="https://pyo3.rs/v0.23.5/">PyO3 0.23.5公式仕様</a>。</li>
<li>本実装の実測: results/metrics.csv、runs/*.json、receipt.json、verification.json。入力の座標照合: evidence/kicad_oracle_summary.json。</li></ul>
<p class="muted">このHTMLは画像を内包しており、単独で閲覧できます。外部への通信や実行コードは含みません。</p></section></main></html>'''
    target = output / "report.html"
    target.write_text(body, encoding="utf-8")
    # Compact text sibling for review without a browser.
    lines = ["# HiePlace 独立実装・比較結果", "", "評価値と処理時間は全試行の中央値です。", "",
             "|基板|人手／基準|ランダム|同時間局所探索|階層配置|対ランダム削減|対基準差|時間秒|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary:
        lines.append(f"|{row['board']}|{row['human']:.2f}|{row['random_median']:.2f}|"
                     f"{row['flat_matched_median']:.2f}|{row['hierarchical_median']:.2f}|"
                     f"{row['paired_reduction_percent']:.1f}%|{row['versus_human_percent']:+.1f}%|"
                     f"{row['runtime_median_s']:.3f}|")
    lines += ["", "原著の同一データ・同一実行条件の追試ではなく、原著数値の再現は未検証です。",
              "配線完了率・製造性は未評価です。詳細条件・全画像は report.html、全測定値は metrics.csv にあります。", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return target
