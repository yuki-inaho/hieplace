# hieplace ドキュメント

比較実験の入力、保存結果、`justfile` はプロジェクトのソースツリーと再現用 tar.zst に収録しています。

- インストール、基板1枚の配置、KiCad への書き出し。[使い方](usage.md)
- 付属の比較結果、実験の再実行、コードの構成。[比較実験](reproduction.md)
- 評価条件、要求の達成状況、原著との差分。[SSoT](SSOT.md) · [論文分析](paper_analysis.md) · [設計判断](adr/)
- 原著と現行実装の照合、確認した不具合、E2E テスト。[実装レビュー](implementation_review.md)
- 基板の出典と正規化、Rust 拡張、KiCad への書き出し仕様。[入力データ](data_sources.md) · [Python / Rust 境界](native.md) · [KiCad 書き出し](kicad_export.md)
- Python パッケージと tar.zst の配布、ハッシュ付き復元。[配布と復元](archive.md)
