# 配布と検証付き復元

## Python パッケージ

`just package` は `dist/` に Python ソース配布物（sdist）を作り、その sdist から wheel をビルドします。`uv build --no-sources` でも実行できます。sdist には Python / Rust ソース、ロックファイル、利用ガイドを収録しています。wheel には `hieplace` CLI と PyO3 拡張が入ります。比較実験の入力・測定値・証拠は再現用 tar.zst に含まれます。[インストール手順](usage.md)

## 再現用 tar.zst

`just pack` は `dist/hieplace.tar.zst` を生成します。外側は zstd の圧縮レベル 12、内側は `hieplace/` を共通の先頭ディレクトリとする tar です。圧縮処理には Python の `zstandard==0.23.0` を使います。

次の範囲だけを同梱します。

- `src/`、`rust/src/`、`rust/Cargo.toml`、`rust/Cargo.lock`：再構築するソースと Rust 依存関係。
- `tests/`、`scripts/`、`data/`：テスト、実行手順、採用した公開基板とライセンス。
- `docs/`、`results/`、`evidence/`：設計判断、測定結果、画像、検証記録。
- ルートの `README.md`、`LICENSE`、`pyproject.toml`、`uv.lock`、`.python-version`、`.gitignore`、`experiments.toml`、`rust-toolchain.toml`、`justfile`。

`data/sources/` と `data/boards/` の対象は `data/manifest.json` に記載した採用基板です。環境ディレクトリ、キャッシュ、Rust のビルド結果、共有ライブラリ、既存アーカイブ、コアダンプ、不採用の基板は含めません。配布対象に記号リンクがある場合は失敗させます。1 ファイル 128 MiB、展開前の非圧縮データ 512 MiB を上限としています。

## 再現性

tar 内の項目は名前順です。所有者 ID は 0、所有者名は空、ファイル権限は `0644`、変更日時は `2026-11-28 00:00:00 UTC` に統一します。元ファイルの日時や権限は変更しません。

同じファイル内容と同じ圧縮実装に対し、元ファイルの変更日時を変えた２回の生成でアーカイブ全体のバイト列が一致することをテストしています。Python、tar、zstd の異なる版をまたぐ圧縮バイト列の同一性は未検証です。計算結果自体の再現条件は実験設定と測定記録を参照してください。

## 整合性の確認

同梱する `SHA256SUMS` は、全配布ファイルの SHA-256 を相対パス付きで列挙します。自身のハッシュは再帰を避けるため含めません。`pack_project` が返す外部の記録にはアーカイブ全体のハッシュ、圧縮後サイズ、配布ファイル数、非圧縮の合計サイズを含みます。この外部記録は `dist/` など配布対象外へ保存します。

同梱ハッシュは破損や一部ファイルの改変検知に用います。ハッシュ一覧も同時に変更されたアーカイブの出所を保証するものではありません。配布時の外部ハッシュと照合すると、アーカイブ全体を確認できます。

## 復元

既存の実行環境がある場合は、公開 API `hieplace.archive.unpack_archive(archive, destination)` を使用します。復元先は `destination/hieplace/` です。旧アーカイブも読み込めます。旧形式の復元先は `destination/hieplace_repro/` です。

同じ処理をコマンドから実行できます。

```sh
uv run --locked hieplace unpack dist/hieplace.tar.zst /path/to/destination
```

復元関数は、すべての項目のパス・種類・サイズ・重複・ファイル親子関係と、全ファイルの SHA-256 を検証してから書き込みます。絶対パス、`..`、Windows のドライブ形式、記号リンク、ハードリンク、一覧にないファイル、既存プロジェクトへの上書きを拒否します。復元時にコードを実行することはありません。

新しい機械では、zstd 対応の tar を用いて通常の展開もできます。

```sh
mkdir restore
tar --zstd -xf hieplace.tar.zst -C restore
cd restore/hieplace
sha256sum --check SHA256SUMS
uv sync --locked
just test
just verify
```

この通常の展開方法では `tar`、`zstd`、`sha256sum` が必要です。最初に `SHA256SUMS` の全項目が `OK` であることを確認します。`SHA256SUMS` はアーカイブごとに生成します。[構築環境](usage.md)

検証付き復元関数は、検証に失敗した場合は新しい復元先を作りません。検証後のディスク書き込みで容量不足などが起きた場合には、新しく作ったディレクトリの一部が残る可能性があります。既存のプロジェクトは上書きしません。

## 検証範囲

`uv run --locked pytest tests/test_archive.py` は次を確認します。

- 全データの保存と復元、メタデータの正規化、不要ファイルの除外。
- 日時変更後も圧縮バイト列が同一であることと、アーカイブ自身が混入しないこと。
- 改変された内容、未列挙の項目、重複名、危険なパス、リンク、ファイル親子衝突の拒否。
- 検証失敗時に復元先を作らないことと、既存プロジェクトの上書き拒否。

`justfile` は環境同期、Rust 再構築、テスト、静的検査、データ作成、比較実験、保存結果検証、報告書生成、KiCad 出力、指定条件の再実行、配布生成の入口をまとめています。`just --list` で一覧を表示します。今回の動作確認は Linux と Bash、just 1.40.0 で行っています。
