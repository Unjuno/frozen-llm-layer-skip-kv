# 15｜各層直前の状態を使う修正版：実験準備とCPU検証

> **2026-12-02の判定：検証→学習→保存・再読込→開発評価→参照計測まで実行完了。** 現行 `layerwise_pre_state_v1` の実験経路を確認した。品質改善・学習後の層削減・GPU高速化は実証していない。旧Pilot A–Dとは別の記録である。

[集約JSON](../results/qwen3_layerwise_readiness_2026-12-02.json)に結果、条件、全証拠ファイルのSHA-256を保存した。[生の実行記録](../results/layerwise_2026-12-02/)には失敗した検査も残している。

## 1. 修正した構成

- 中間26層それぞれに線形予測器を配置し、第1Attentionの共有活性と、対象層の計算直前の実入力を読む。
- 前の層の実行／Skipを反映した状態から、次の判断を行う。全層実行した教師状態や未来の層出力を入力にしない。
- 第1BlockはMLPまで実行し、最終Blockも必ず実行する。本体は凍結し、追加した53,274パラメータだけを学習する。
- 初段のTapは残差加算前／後を切替可能。今回の実重み検査は `post_residual`、合成検査は両方を使う。
- 層ごとの対数確率の集約でも勾配を保持する。旧一括予測のcheckpointを修正版へ誤読しない。
- モデルとTokenizerは同じ固定revisionのsnapshotから読み込む。ダウンロード済みならオフラインでも起動できる。
- Lazy KVは全デバイスで位置ごとの補完を行う参照実装とした。一括GEMMの最適化は別途検証する。

仕様とパラメータ数の定義は[11](11_SHARED_ACTIVATION_ROUTING.md)、学習の根拠と制約は[02](02_ROUTER_TRAINING.md)、実装は[参照実行器](../src/frozen_skip/qwen3_reference.py)を参照。

## 2. 実行条件

| 項目 | 今回の条件 |
|---|---|
| CPU | AMD EPYC 9V74 80-Core Processor。実行は1スレッド |
| クロック | 固定なし。事前の単発観測は約2,596 MHzで、計測期間のクロック保証ではない |
| GPU | 使用していない。CUDAなし |
| OS / Python | Linux x86_64、Python 3.12.16 |
| 依存 | PyTorch 2.8.0+cpu、Transformers 4.57.3。[実環境の制約ファイル](../requirements/cpu-layerwise-tested.txt) |
| 精度・Backend | 本体／予測器FP32、eager Attention、DynamicCache、compileなし |
| Batch | 1。Decodeは1回1トークン |
| 実モデル | Qwen/Qwen3-0.6B、28層、hidden幅1,024 |
| 固定revision | `c1899de289a04d12100db370d81485cdf75e47ca` |
| Seed | 20261125、1 seedのみ |
| 実重みの数値検査 | 26トークンの入力、6 Decode位置、固定6マスク系列および実予測器による選択 |
| 学習 | 添付の8問、1 epoch、各問4 rollouts、生成上限16トークン、Eager KV |
| 学習設定 | 初期ON率0.85、探索0.05、学習率0.0001、費用係数0.02。品質ゲートあり |
| 開発評価 | 添付の別4問、生成上限16トークン、決定的な予測器判断 |

参照壁時計値は生JSONに中央値と範囲を保存した。クロック固定・専有環境を伴う速度比較ではない。合成smokeと実重み検査の初期工程は一部並行したため、ここから高速化率を主張しない。

## 3. 機構と数値検証の結果

| 検査 | 結果 | 証拠 |
|---|---|---|
| 全テスト | **44 PASS** | [pytestログ](../results/layerwise_2026-12-02/pytest.log) |
| 両入力への依存・逐次順序 | 初段活性を固定して先行層の判断を変えると、後続状態と判断が変わることを確認 | [中核テスト](../tests/test_qwen3_reference.py) |
| 合成モデル・両Tap | 全ON／Native、Eager／Lazy、実予測器の経路比較がPASS | [pre](../results/layerwise_2026-12-02/smoke_verify_pre_residual.json)・[post](../results/layerwise_2026-12-02/smoke_verify_post_residual.json) |
| 合成モデル・両KV方式の学習 | 各方式2回の更新、全予測器更新、本体不変、checkpoint往復のLogits差0 | [Eager](../results/layerwise_2026-12-02/smoke_smoke_train_eager.json)・[Lazy](../results/layerwise_2026-12-02/smoke_smoke_train_lazy.json) |
| 実重み・Native対全ON | 最大Logits絶対差 **0.0** | [実重み検査](../results/layerwise_2026-12-02/pilot_verify_real.json) |
| 実重み・固定6マスクのEager対Lazy | 全ケースで最大Logits絶対差 **0.0** | 同上 |
| 実重み・特徴量から選択した経路 | Eager／Lazyの全マスク一致、最大Logits絶対差 **0.0**。各6トークンで156回の予測器呼出し | 同上 |
| 実重み・学習 | 32 rollouts、**8回の有効更新**、53,274パラメータ | [学習記録](../results/layerwise_2026-12-02/pilot_train.json) |
| 実重み・各予測器の更新 | **26個すべて**で初段入力側・現在状態側の重みが非ゼロ。全パラメータ有限 | [パラメータ検査](../results/layerwise_2026-12-02/pilot_head_parameter_audit.json) |
| 実重み・保存／再読込／評価 | 学習で保存したcheckpointを別プロセスの評価で読み込み、全工程終了コード0 | [実行manifest](../results/layerwise_2026-12-02/pilot_manifest.json) |

実重みの重み検査は、初期化時に重みがゼロであったことに対する差の確認である。重みが変わった事実だけでは、入力情報を有用に使う方策を学習したといえない。合成学習は人工的なON率報酬であり、タスク品質の学習とは区別する。

## 4. 開発評価：有効性は未達

| 方式 | 完全一致の正解数 | 中間層の平均実行率 |
|---|---:|---:|
| 元モデル | 0 / 4 | 100% |
| 交互層の固定実行 | 0 / 4 | 50% |
| 4層ごとの固定実行 | 0 / 4 | 約26.9% |
| 学習後の修正版 | **0 / 4** | **100%** |

[全生成結果](../results/layerwise_2026-12-02/pilot_dev.json)。学習後の決定的な判断は全ONで、生成文字列も4問とも元モデルと一致した。

**事実：** 学習・再読込は動作したが、この設定では学習後の層削減も品質改善も観測していない。元モデル自体が0/4であり、品質比較に使う課題・生成長・採点条件の確認が先に必要である。4問・1 seedから統計的な優位性や非劣性は判定しない。学習の文字列類似度と平均ON率は代理指標で、正解率やGPU実費用そのものではない。

## 5. 実行時に発見して直した二つの問題

### 5.1 オフラインのTokenizer読み込み

Transformers 4.57.3のTokenizer処理が、キャッシュ済みQwenでも別モデル系統の判定のためHubへ問い合わせ、オフライン起動を失敗させた。先に固定revisionのsnapshotを解決し、その同じディレクトリからモデルとTokenizerを読み込む形に修正した。ネットワークを拒否した条件での読み込みと、回帰テストを追加した。[CLIテスト](../tests/test_experiment_cli.py)。

### 5.2 一括Lazy射影のFP32差

最初の実重み検査では、固定randomマスクのEager／一括Lazy比較で最大差 **0.000324249267578125** が生じ、既存の絶対許容差 **0.0002** を超えた。[失敗記録](../results/layerwise_2026-12-02/failed_batched_verify.json)。

同じ保存入力を使った診断で、入力RMSNormとRoPEのcos／sinは一致し、K/VのLinear射影の段階から差が生じることを確認した。位置ごとに同じ射影処理を適用すると、比較した911,616個のLogitsはEagerと完全一致した。[診断結果](../results/layerwise_2026-12-02/batching_diagnostic.json)。この診断JSONのソースSHAは補完処理を修正する前の状態を記録している。

参照実装を位置別補完に変更し、許容差は緩めていない。混在したSkip／再開に対してLogitsと全層KVが完全一致するCPU回帰テストを追加した。旧一括処理をプロセス内だけに戻した負の対照では、このテストが失敗することも確認した。

この変更は、KVを必要時まで遅延する性質と、最後まで参照しないKVの射影を省ける性質を保つ。一方、一括GEMMによる加速は参照実行器で使わない。[射影Microbenchmark](../experiments/qwen3/bench_kv_projection.py)は別の最適化検証として残す。今回の完全一致を他環境や任意長への数学的保証にはしない。

## 6. 再実行

依存導入済みのリポジトリで、以下を実行する。各起動は新しい保存先を作る。

```bash
python scripts/run_pilot.py --stage smoke --device cpu --routing layerwise
python scripts/run_pilot.py --stage pilot --device cpu --routing layerwise --kv-mode eager
```

初回の実モデル実行は重み取得のためネットワークが必要。ダウンロード済みの固定revisionでオフライン実行する場合：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/run_pilot.py --stage pilot --device cpu --routing layerwise
```

データ、生成長、学習回数、Tap、KV方式は[Runbook](13_EXPERIMENT_RUNBOOK.md)の引数で指定する。CUDAでのコマンドは用意したが、今回CUDA環境を検証したという意味ではない。

## 7. H/T/D/C/Uと判断の範囲

| 分類 | 今回の判断 |
|---|---|
| H | 層ごとの二入力判断、予測器だけの更新、同じ経路のKV整合が、明記したCPU条件で成立する |
| T | 44テスト、両Tap・両KVの合成試験、固定revisionの6位置Replay、8問×4 rollouts、4問の開発評価 |
| D | 実験経路と限定的な数値検査はPASS。品質改善・層削減・GPU高速化の実証は未達／UNCERTAIN |
| C | 初段だけを読む誤配線、教師経路の状態使用、勾配切断、KV順序の不整合、一括演算の丸め差、全ONへの固定 |
| U | 1 seed、極小の開発集合、品質・費用代理値、生成長、Backend依存、クロック未固定。品質・速度の合成不確かさ・包含係数は未推定 |

関連する分野は、**強化学習**（逐次方策と報酬）、**数値計算**（演算形状と丸め）、**計算機システム**（KV・同期・実時間）である。それぞれについて、更新の有無、数値整合、実測速度を別の証拠で判断する。

**ERROR CHECK：** 最終smokeと実モデルpilotのmanifestに記録したPythonソースのSHA-256は、公開する実行コードと一致する。過去Pilotの数値は変更していない。CPUでの起動完了を、有効性や学術的新規性の結論へ拡張していない。

[実行手順](13_EXPERIMENT_RUNBOOK.md)｜[評価設計](04_EVALUATION.md)｜[設計判断](DECISIONS.md)
