# Research Protocol｜研究方法の入口

現行の主構成は、**各中間層に置いた線形予測器が、共有した第1Attention活性と対象層直前の実状態から、その層の実行を逐次決める方式**。LLM本体は凍結し、追加した予測器群だけを生成報酬で学習する。第1BlockはMLPまで完成させ、最終Blockも常時実行する。

| 目的 | 正本 |
|---|---|
| 研究目的と固定仕様 | [01 研究の骨格](01_FOUNDATIONS.md) |
| 二つの入力と層ごとの判断時点 | [11 共有活性と予測器](11_SHARED_ACTIVATION_ROUTING.md) |
| 逐次方策の学習 | [02 学習](02_ROUTER_TRAINING.md) |
| 実験を起動する | [13 Runbook](13_EXPERIMENT_RUNBOOK.md) |
| KVの正確性 | [03 Cache](03_KV_CACHE.md) |
| 公平な比較と段階判定 | [04 評価](04_EVALUATION.md)・[05 ゲート](05_GATES.md) |
| 訂正履歴・公開方針 | [判断ログ](DECISIONS.md)・[運用](REPOSITORY_POLICY.md) |

旧 `early_global` とPilot A–Dは履歴・比較対象として保存する。旧結果は修正版の有効性を検証していない。06–10の旧構成に依存する補助分析も、現行仕様を上書きしない。[文書ガイド](README.md)を参照。
