# 比較実験

## 保存済み結果

Antmicro の HDMI EDID debug board と PMOD I3C sensor board、および合成基板で比較しました。人手または設計した基準配置、合法なランダム配置、同時間の局所探索、階層配置を並べています。代表画像は事前に固定した seed 11 で、集計は各基板5試行の中央値です。原著の性能値の再現は未検証です。[実験条件と達成状況](SSOT.md)

- 配置画像、比較表、評価条件を含む [HTML 報告書](../results/report.html)。
- [結果の概要](../results/REPORT.md)、数値の正本である [全測定値 CSV](../results/metrics.csv)、[測定値 JSON](../results/metrics.json)。
- [PNG / SVG](../results/figures/)、[KiCad の配置ファイル](../results/kicad/)。
- [実行記録](../results/receipt.json)、[保存配置の再計算](../results/verification.json)、[当時のテスト記録](../evidence/final_tests.txt)。

重み付き HPWL は各ネットに接続する端子の外接矩形の幅と高さの和を求め、ネットごとの重みを掛けて合計した値です。配線長の推定に用います。端子間の直線は接続関係を表します。配線完了率、信号品質、製造適合性は別途評価が必要です。[測定契約](SSOT.md#4-比較契約)

## 再実行

プロジェクト直下で実行します。`just` は Bash を使用します。`uv` と Rust の構築条件は [使い方](usage.md) にあります。

```sh
just sync
just test
just lint
just verify
just replay
```

`just benchmark` は [experiments.toml](../experiments.toml) に従って実基板2件と合成基板2件を各5試行し、`results/` を更新します。2コアの合成基板では、同じ合法シード・許容領域・制限時間で、MILP の分離方向の固定だけを切り替えます。比較値は各試行の `stages.mp_ablation` と HTML 報告書に保存します。短い動作確認には合成基板1件を別のディレクトリに出力できます。

```sh
uv run --locked hieplace benchmark --config experiments.toml --boards synthetic_core_27 --seeds 11 --out smoke_results
uv run --locked hieplace verify --results smoke_results
uv run --locked hieplace report --results smoke_results
```

`just report` は保存した配置・測定値から図と報告書を再生成します。`just data` は固定した原データから基板 JSON を再生成します。`just export` は比較実験の代表配置を KiCad に書き出します。入力条件と依存関係は [入力データ](data_sources.md) と [KiCad 書き出し](kicad_export.md) を参照してください。`just --list` で全手順を確認できます。

`just replay` は保存した局所探索と同じ種・反復数で配置を照合します。時間制限付きのソルバーや同時間の比較は、実行機と負荷に応じて結果が変わり得ます。

KiCad の往復テストで別の Python を使う場合は `KICAD_PYTHON=/path/to/python just test` で指定します。同梱基板の形式に対応する KiCad 9.0 系の `pcbnew` が必要です。

`just test-e2e` は小さな2モジュールの JSON 基板を別プロセスの CLI に渡し、緩和・優先部品の DP・MILP・Rust 探索の実行記録と、合法性・固定部品・端子 HPWL・CSV/JSON 出力を照合します。測定値を改変した入力を `verify` が拒否することも確認します。このテストは KiCad を使わず、一時ディレクトリに出力します。

## コードの構成

| 場所 | 責務 |
|---|---|
| `src/hieplace/cli.py` / `board_workflow.py` | CLI と1基板の入出力 |
| `src/hieplace/model.py` / `kicad.py` | 基板モデル、幾何判定、KiCad 読込と正規化 |
| `src/hieplace/placement.py` / `connectivity.py` | 階層配置と共有する優先ネットの交差計算 |
| `src/hieplace/backend.py` / `rust/src/lib.rs` | PyO3 境界、端子 HPWL、幾何判定、局所探索 |
| `src/hieplace/metrics.py` / `benchmark.py` | 指標、比較実験、保存配置の検証と再生 |
| `src/hieplace/visualize.py` / `report.py` | 比較画像と報告書 |
| `src/hieplace/kicad_export.py` / `archive.py` | KiCad 書き出しと再読込、再現用アーカイブ |
| `tests/` / `evidence/` | テストと比較実験当時の検証記録 |

実装は [MIT](../LICENSE) です。同梱した Antmicro の基板は元の Apache-2.0 ライセンスに従います。[基板の出典と使用版](data_sources.md)
