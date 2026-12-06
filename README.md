# Frozen LLM Layer Skipping × Deferred KV Reconstruction

> **2026-12-05：実測費用で保留KVの分割を選び、有限最適性をLeanで検査。** 各層の二入力予測器は維持し、`--kv-plan-profile`で機器・精度ごとの費用表を使う。数理モデルと完全証明は[17](docs/17_MATHEMATICAL_KV_PLANNER.md)、現行仕様に対応する先行研究は[18](docs/18_PRIOR_ART_APPLICABILITY.md)、測定と限界は[19](docs/19_CALIBRATED_PLANNER_RESULTS.md)。固定batchedの測定は[16](docs/16_POOLED_KV_OPTIMIZATION.md)に保存する。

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
python scripts/run_pilot.py --stage smoke --device cpu \
  --kv-mode batched --kv-chunk-size 128
```

事前学習済みQwen3-0.6Bの正確性確認、および検証→学習→開発評価を実行する場合：

```bash
python scripts/run_pilot.py --stage real --device cpu --dtype bfloat16 \
  --routing layerwise --kv-mode batched --kv-chunk-size 128
python scripts/run_pilot.py --stage pilot --device cuda --routing layerwise \
  --kv-mode batched --kv-chunk-size 128
```

各実行は新しい `runs/` ディレクトリに設定、ログ、結果を保存する。検査失敗や学習更新ゼロでは後続工程を停止する。一括版が既定の数値閾値を満たすかは指定環境で判定し、結果を通すために閾値を自動変更しない。GPUコマンドは利用可能なCUDA環境向けで、GPU検証済みという意味ではない。環境前提、保留長を変えるベンチ、旧checkpointの扱いは[実験Runbook](docs/13_EXPERIMENT_RUNBOOK.md)にまとめる。

## 実装範囲と証拠の境界

- **固定batchedの検証（直前の実装）：** 79テストPASS。実Qwen3-0.6BのCPU・BF16で一括版の数値検証PASS。保留16/32件の固定経路では逐次補完よりDecode時間中央値が約27%短縮したが、少量保留では優位を確認できない。測定条件・全結果・未完了項目は[16](docs/16_POOLED_KV_OPTIMIZATION.md)。
- **現行の対象：** Qwen3-0.6B、Prefill全層実行、Decode時のみ逐次判断、Batch 1、Eager／逐次Lazy／Batched KV。Batchedは同じ層の保留入力をまとめて射影し、保留分をCacheへ1回で追加する。同じトークンの連続した恒等スキップ区間では保存入力を共有する。実装は[実行器](src/frozen_skip/qwen3_reference.py)、学習・検証は[CLI](experiments/qwen3/run.py)。
- **容量の制約：** `--kv-chunk-size 128` は1回の射影に渡す位置数の上限で、保留入力の総メモリ上限ではない。通常のRoPEとDynamicCacheを対象とし、遅延方式では非標準RoPEを拒否する。[Cache契約](docs/03_KV_CACHE.md)。
- **旧測定：** 2026-11のCPU正確性試験と[Pilot A–D](docs/14_EARLY_ACTIVATION_PILOT.md)は、旧一括予測または限定された候補選択の診断。各中間層の実状態を読む修正版は測っていない。
- **未実証：** 修正版の品質改善、最良固定経路に対する優位、GPU高速化、学術的新規性。合成モデルの更新確認だけでこれらを主張しない。
- **第2段階：** Nanbeige4.3-33Bへの移植と予測器の再学習。Qwen3の実行器をそのまま適用できるとはしていない。

## 数学的に最適化する範囲

保留した同じ層の入力を、実測・数値検査済みのサイズへ分割する。最小化するのはpacking・norm・K/V・RoPE・出力copyを含む加法的な費用表。完全被覆と最小費用を独立に検査し、機器・dtype・Torch build・実行器hashなどが校正時と違えば停止する。最適化器は現在までの保留件数だけを使い、未来の実行／スキップを知る必要はない。

新規のPythonテストを含む122件がPASS。実Qwen3・CPU BF16の26中間層×32サイズを校正し、全候補が数値ゲートを通過した。実測表に対するLean 4.19.0の証明と、壊した証明書を拒否する負例も検査した。**費用表内の最適性、実時間短縮、ルータ品質はそれぞれ別に判定する。** 制約なし4条件と容量制約付き1条件の追加性能判定はいずれもUNCERTAIN。固定batchedを既定として保持する。比較結果・再現条件・未検証範囲は[19](docs/19_CALIBRATED_PLANNER_RESULTS.md)。

```bash
python experiments/qwen3/calibrate_kv.py --model synthetic --max-size 32 \
  --seed 20261205 --output runs/kv_profile.json
python experiments/qwen3/bench_kv_planner.py --model synthetic \
  --seed 20261205 --profile runs/kv_profile.json \
  --flush-diagnostics --output runs/kv_planner_benchmark.json
```

実モデル、学習・評価への適用、workspace制約、Lean証明書の生成は[Runbook](docs/13_EXPERIMENT_RUNBOOK.md)。DPやKV再構成自体を新規性とは主張しない。初段Attention参照を各層の現在状態へ加える価値は、current-only・constant-input・最良固定経路などの対照と比較して実証する。

## 文書

| 読む順番 | 文書 | 内容 |
|---|---|---|
| 1 | [01 研究の骨格](docs/01_FOUNDATIONS.md) | 現行仕様と目的 |
| 2 | [11 共有活性と層ごとの予測器](docs/11_SHARED_ACTIVATION_ROUTING.md) | 二つの入力、判断時点、パラメータ数 |
| 3 | [02 学習](docs/02_ROUTER_TRAINING.md) | 逐次条件付き方策と生成報酬 |
| 4 | [13 実験Runbook](docs/13_EXPERIMENT_RUNBOOK.md) | 再現用コマンドと実装前提 |
| 5 | [03 KV補完](docs/03_KV_CACHE.md)・[04 評価](docs/04_EVALUATION.md) | 正確性と実証条件 |
| 6 | [16 一括KV最適化](docs/16_POOLED_KV_OPTIMIZATION.md) | 保留・一括射影・共有保存の実装と測定範囲 |
| 7 | [17 数学的最適化](docs/17_MATHEMATICAL_KV_PLANNER.md)・[形式証明](formal/README.md) | 費用モデル、完全証明、実装の前提 |
| 8 | [18 先行研究の適用](docs/18_PRIOR_ART_APPLICABILITY.md) | 方法節・入力・KV意味論・移植の境界 |
| 9 | [19 校正と比較測定](docs/19_CALIBRATED_PLANNER_RESULTS.md) | 数値検証、全体時間、モデル誤差と限界 |

[文書ガイド](docs/README.md)／[設計判断ログ](docs/DECISIONS.md)／[先行研究台帳](docs/PRIOR_ART_AND_ATTRIBUTION.md)。06–10の旧構成に依存する補助分析は履歴資料として区別する。[MIT License](LICENSE)は本リポジトリ独自の成果物に適用し、第三者のモデル重み・データの権利は別に扱う。

### CPU準備の再構築（2026-12-05）

公開版を基点として、4入力条件の比較と固定GSM8K分割の識別・採点を再構築し、CPUで163テストを検査した。**GPU実験はまだ保留。** 旧ローカルコミットとは別物であり、未復元の実験工程を [再構築記録](docs/20_RECOVERY_PRE_GPU.md) に明記した。

2026-12-06: [実験起動・比較・記録の手順](docs/21_EXPERIMENT_LAUNCH.md) を追加。CPU構造検査169件PASS、GPU未実行。

2026-12-06 最新：[CPU実モデルpreflight・GPU開始手順](docs/22_CPU_PREFLIGHT.md)。196テストPASS、511位置の長区間検査PASS、実モデル更新・再読込の診断済み。GPU/公式Test未実行。Leanは固定Batched主実験の開始条件ではない。
