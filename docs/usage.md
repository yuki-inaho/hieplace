# インストールと使い方

Python 3.11 / 3.12 に対応します。確認済みの環境は Linux x86_64 です。ソースからの構築には `uv`、Rust 1.85.1 を取得できる `rustup`、C リンカーが必要です。Rust のバージョンは `rust-toolchain.toml` に固定しています。

## インストール

ソースディレクトリから実行します。

```sh
uv tool install .
hieplace --version
```

配布済み wheel からは `uv tool install /path/to/hieplace-….whl` でインストールできます。対応する OS と CPU 向けの wheel を使う場合、インストール先に Rust は不要です。ソースツリーのロック済み環境で使う場合は `uv sync --locked` の後、以下の `hieplace` を `uv run --locked hieplace` に置き換えてください。

## 基板を配置する

```sh
hieplace place input.kicad_pcb --out placement.json --seed 11
```

入力には KiCad の `.kicad_pcb` または正規化済みの基板 JSON を指定できます。付属の [基板 JSON](../data/boards/pmod-i3c-sensor-board.json) もそのまま使えます。既定では固定部品を保ち、可動部品は乱数種に従って矩形モデル内に初期配置します。入力座標から始める場合は `--initial source` を指定します。その場合、入力座標が指定された形状・間隔の制約を満たす必要があります。

- `--clearance` は矩形間などに追加する間隔です。単位は mm で既定値は 0 です。
- `--time-limit` は混合整数ソルバーの時間上限です。既定値は 5 秒です。
- `--iterations` は Rust で行う局所探索の反復数です。既定値は 20,000 です。
- `hieplace place --help` で全オプションを表示できます。

結果 JSON には正規化した基板データ `board`、部品順の `poses`、実行条件と前後の重み付き HPWL を保存します。各 pose は、基板モデル上の中心位置と元の角度からの追加回転を `[x_mm, y_mm, quarter_turns]` で表します。

## KiCad で開く

```sh
hieplace export-board placement.json input.kicad_pcb --out placed.kicad_pcb
```

書き出しには元基板の形式に対応する `pcbnew` を読み込める Python が必要です。同梱基板は KiCad 9.0 系で開けます。既定の `/usr/bin/python3` 以外を使う場合は `--pcbnew-python` を指定します。配置時と同じ元基板を渡してください。出力先は元基板と別に指定します。書き出したファイルには変更後の配置と基板外形が入り、既存の配線・ビア・ゾーンは除去されます。

部品は占有矩形で扱います。基板の水平・垂直な `Edge.Cuts` は、切り欠きや開口も含めて計算します。曲線、斜めの辺、フットプリント内の `Edge.Cuts` を含む基板は、読込時に理由を表示して停止します。KiCad で配線と設計規則検証を行ってから製造工程へ進んでください。[入力モデル](data_sources.md) · [KiCad 書き出し仕様](kicad_export.md)
