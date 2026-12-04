# 研究文書ガイド

> **2026-12-05：保留KVの一括補完を復帰。** 各中間層の線形予測器が「第1Attentionの共有活性＋対象層直前の実状態」から逐次判断する仕様は維持する。予測器の正本は01と11、保存・一括補完の正本は03。旧一括予測の仕様・実測は履歴として区別する。

> **数理最適化の追加：** 実測費用表を使う分割planner、証明書検査、Lean検証を[17](17_MATHEMATICAL_KV_PLANNER.md)に追加。現行仕様の先行研究は[18](18_PRIOR_ART_APPLICABILITY.md)、実測は[19](19_CALIBRATED_PLANNER_RESULTS.md)。

## 現行仕様と実験

| 順番 | 文書 | 役割 |
|---|---|---|
| 1 | [01 研究の骨格](01_FOUNDATIONS.md) | 目的、固定仕様、実装範囲 |
| 2 | [11 活性共有と各層の線形予測器](11_SHARED_ACTIVATION_ROUTING.md) | 二つの入力、判断時点、形状、Tap |
| 3 | [02 方策学習](02_ROUTER_TRAINING.md) | 逐次条件付き確率、RLOO、凍結範囲 |
| 4 | [13 実験Runbook](13_EXPERIMENT_RUNBOOK.md) | smoke／実重み検証／学習・評価のコマンド |
| 5 | [03 正確なKV補完](03_KV_CACHE.md) | 実際のSkip経路の層入力から補完する不変条件 |
| 6 | [04 評価](04_EVALUATION.md)・[05 ゲート](05_GATES.md) | 実行可能性と研究仮説の実証の区別 |
| 7 | [16 一括KV最適化](16_POOLED_KV_OPTIMIZATION.md) | 保存共有、チャンク射影、Cache一括追加の測定と限界 |
| 8 | [17 費用表と数学的最適化](17_MATHEMATICAL_KV_PLANNER.md) | 完全証明・Lean・実測との適合条件 |
| 9 | [18 先行研究の適用](18_PRIOR_ART_APPLICABILITY.md) | 方法節確認と適用できる範囲 |
| 10 | [19 校正と比較測定](19_CALIBRATED_PLANNER_RESULTS.md) | 実測費用、独立検証、合否と限界 |

[Qwen3実行器](../src/frozen_skip/qwen3_reference.py)／[検証・学習CLI](../experiments/qwen3/run.py)／[実験の一括起動](../scripts/run_pilot.py)／[開発評価](../experiments/qwen3/evaluate.py)／[保留長を変えるKVベンチ](../experiments/qwen3/bench_pooled_kv.py)。合成smokeはモデル重みの取得を必要としない。実重みの評価はモデルRevisionを固定する。`--kv-mode batched` が一括補完、`lazy` が位置ごとの参照である。

## 履歴資料

| 資料 | 読む際の制約 |
|---|---|
| [12 CPU正確性Pilot](12_CPU_CORRECTNESS_PILOT.md) | 旧合成Decoderの実測。修正版の逐次予測器を検証したものではない |
| [14 Pilot A–D](14_EARLY_ACTIVATION_PILOT.md) | 旧一括予測または限定候補診断。数値は保持し、新構成の証拠に読み替えない |
| [06 最適化対象](06_OPTIMIZATION_TARGETS.md)・[07 学習候補](07_POLICY_LEARNING_PIPELINE.md) | 旧構成に基づく補助分析。現行学習仕様は02 |
| [08 初回KV需要](08_KV_FIRST_USE_MODEL.md)・[09 最終ON](09_LAST_USE_BOUND.md) | 明記された固定経路・Cache条件下の分析。現行方策に依存する部分は再検討が必要 |
| [10 新規性監査](10_NOVELTY_AND_RATIONALITY.md)・[先行研究台帳](PRIOR_ART_AND_ATTRIBUTION.md) | 旧構成に対する比較を含む。修正版の新規性を確定していない |

## 運用

[設計判断ログ](DECISIONS.md)は訂正理由を追記する。[リポジトリ運用規約](REPOSITORY_POLICY.md)は公開・コミット方針を定める。[RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md)は旧URLからの入口として残す。

実装の存在、正確性検査のPASS、タスク品質の向上、GPU高速化、学術的新規性は別々の主張として扱う。同じマスクを続けさせることや、マスクを変化させること自体を報酬にしない。
