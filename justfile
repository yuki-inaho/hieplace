# 環境と作業手順は docs/README.md を参照してください。
set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

# ロック済み Python 依存関係と Rust 拡張を構築します。
sync:
    uv sync --locked

# Rust 拡張を release 設定で再構築します。
build:
    uv run --locked maturin develop --release --locked

# 配布用の sdist を作り、そこから wheel をビルドします。
package:
    uv build --no-sources

# 数学・幾何・読込・比較・配布の契約テストを実行します。
test:
    uv run --locked pytest

# 小さな2モジュール基板で CLI から配置・結果照合まで確認します。
test-e2e:
    uv run --locked pytest -q tests/test_e2e.py

# ソースとテストの静的検査を実行します。
lint:
    uv run --locked ruff check src tests scripts data

# 固定した公開ソースから比較用データを生成します。
data:
    uv run --locked python data/prepare.py

# 固定条件の比較実験を実行します。
benchmark:
    uv run --locked hieplace benchmark --config experiments.toml --out results

# 保存済み配置・原データ・測定値を検証します。
verify:
    uv run --locked hieplace verify --results results

# 保存済みの配置・測定値から比較画像を再生成します。
render:
    uv run --locked python scripts/render_saved.py --results results

# 比較画像を更新し、保存済み測定値から報告書を再生成します。
report: render
    uv run --locked hieplace report --results results

# KiCad pcbnew を持つ Python で最適化後の基板を出力します。
export:
    uv run --locked hieplace export --results results --pcbnew-python /usr/bin/python3

# 同じ保存結果を指定基板・乱数種で再現して照合します。
replay:
    uv run --locked hieplace replay --results results --board pmod-i3c-sensor-board --seed 11

# ソース・データ・結果をハッシュ付き tar.zst にまとめます。
pack:
    uv run --locked hieplace pack
