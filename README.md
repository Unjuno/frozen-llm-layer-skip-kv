# Frozen LLM Layer Skipping × Deferred KV Reconstruction

> **2026-12-02：各中間層で判断する構成へ実装を訂正。** 既定は `layerwise`。旧来の一括予測は `early_global` として明示的に残す。旧Pilotの測定値は保存しているが、修正版の性能の証拠には使わない。[修正版の検証記録](docs/15_LAYERWISE_READINESS.md)。

## 何を研究するか

**凍結したLLMの各中間層に線形予測器を置き、「第1層Attentionの共有活性」と「その中間層を計算する直前の実際の状態」の両方から、その層の実行／スキップを決める。** 判断はトークンごと、層ごとに行う。前の層を実行するかスキップするかによって、後の予測器が受け取る状態も変わる。

第1層Attentionの活性は通常の計算から一度だけ取得する。第1層はMLPまで完成させ、最終層も必ず実行する。Embedding・全Transformer層・LM Headを凍結し、追加した線形予測器だけを生成報酬で学習する。欠損KVの正確な補完は、この動的経路を成立させる支援機構である。

| 項目 | 現行 `layerwise` | 旧比較対象 `early_global` |
|---|---|---|
| 入力 | 共有した初段活性＋各層直前の実状態 | 初段活性のみ |
| 判断時点 | 各中間層の計算直前 | 第1AttentionのTap取得時に全中間層分を一括 |
| 学習対象 | 中間層ごとの線形予測器 | 全中間層分を出す線形層 |
| Qwen3-0.6Bの追加パラメータ | 53,274 | 26,650 |
| 位置付け | ユーザーの意図に合わせた主構成 | 履歴再現・比較用 |

入力を連結することは今回の実装上の選択であり、ユーザーが連結方式を指定したという意味ではない。残差加算前／後のTapは引き続き切替可能。`post_residual` は実装上の既定値であり、優位性を確定していない。[仕様と次元確認](docs/11_SHARED_ACTIVATION_ROUTING.md)。

## 実験を始める

依存導入後、モデル重みのダウンロードを必要としないCPU検査を実行する。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python scripts/run_pilot.py --stage smoke --device cpu
```

事前学習済みQwen3-0.6Bの正確性確認、および検証→学習→開発評価を実行する場合：

```bash
python scripts/run_pilot.py --stage real --device cuda --routing layerwise
python scripts/run_pilot.py --stage pilot --device cuda --routing layerwise --kv-mode lazy
```

各実行は新しい `runs/` ディレクトリに設定、ログ、結果を保存する。検査失敗や学習更新ゼロでは後続工程を停止する。CPUの短い検査は、GPU速度や未知データの品質向上を示さない。環境前提、個別CLI、旧checkpointの扱いは[実験Runbook](docs/13_EXPERIMENT_RUNBOOK.md)にまとめる。

## 実装範囲と証拠の境界

- **現行の対象：** Qwen3-0.6B、Prefill全層実行、Decode時のみ逐次判断、Batch 1、Eager／Lazy KV。Lazyは位置ごとの再構成を使う正確性参照実装で、一括射影は別の最適化検討として扱う。実装は[参照実行器](src/frozen_skip/qwen3_reference.py)、学習・検証は[CLI](experiments/qwen3/run.py)。
- **旧測定：** 2026-11のCPU正確性試験と[Pilot A–D](docs/14_EARLY_ACTIVATION_PILOT.md)は、旧一括予測または限定された候補選択の診断。各中間層の実状態を読む修正版は測っていない。
- **未実証：** 修正版の品質改善、最良固定経路に対する優位、GPU高速化、学術的新規性。合成モデルの更新確認だけでこれらを主張しない。
- **第2段階：** Nanbeige4.3-33Bへの移植と予測器の再学習。Qwen3の実行器をそのまま適用できるとはしていない。

## 文書

| 読む順番 | 文書 | 内容 |
|---|---|---|
| 1 | [01 研究の骨格](docs/01_FOUNDATIONS.md) | 現行仕様と目的 |
| 2 | [11 共有活性と層ごとの予測器](docs/11_SHARED_ACTIVATION_ROUTING.md) | 二つの入力、判断時点、パラメータ数 |
| 3 | [02 学習](docs/02_ROUTER_TRAINING.md) | 逐次条件付き方策と生成報酬 |
| 4 | [13 実験Runbook](docs/13_EXPERIMENT_RUNBOOK.md) | 再現用コマンドと実装前提 |
| 5 | [03 KV補完](docs/03_KV_CACHE.md)・[04 評価](docs/04_EVALUATION.md) | 正確性と実証条件 |

[文書ガイド](docs/README.md)／[設計判断ログ](docs/DECISIONS.md)／[先行研究台帳](docs/PRIOR_ART_AND_ATTRIBUTION.md)。06–10の旧構成に依存する補助分析は履歴資料として区別する。[MIT License](LICENSE)は本リポジトリ独自の成果物に適用し、第三者のモデル重み・データの権利は別に扱う。
