# 13｜Qwen3実験Runbook

> **2026-12-02の現行構成は `layerwise`。** 各中間層が初段共有活性と自分の層直前の実状態を読み、計算直前に実行を選ぶ。[仕様](11_SHARED_ACTIVATION_ROUTING.md)。修正版の測定条件・実行結果は[15 検証記録](15_LAYERWISE_READINESS.md)に記録する。旧2026-11の測定と混同しない。

## 1. 一括実行

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'

# 依存導入後はモデル重みの取得不要
python scripts/run_pilot.py --stage smoke --device cpu

# 固定Revisionの事前学習済みQwen3-0.6Bを検証
python scripts/run_pilot.py --stage real --device cuda --routing layerwise

# 正確性検査 → 学習 → 開発評価 → 参照時間計測
python scripts/run_pilot.py --stage pilot --device cuda \
  --routing layerwise --kv-mode lazy \
  --train-dataset data/pilot/train_multistep.jsonl \
  --dev-dataset data/pilot/dev_multistep.jsonl \
  --epochs 1 --rollouts 4 --max-new-tokens 16
```

CPUで実重みを試すときは `--device cpu --dtype float32` を指定する。GPU環境は利用者が用意する。スクリプトはGPU契約やジョブ登録をしない。

| Stage | 内容 | 結果の意味 |
|---|---|---|
| `smoke` | pytest、両Tapの検査、Eager／Lazy各方式の合成学習・保存・再読込、参照ベンチ | 配線、勾配、更新、Cache、checkpointの技術的検査 |
| `real` | 固定Revisionの事前学習済み重みで数値・経路検査 | 指定した入力・長さ・dtype・Backendでの正確性確認 |
| `pilot` | 実重み検査、実生成RLOO、開発評価、参照ベンチ | 小規模な実行確認と探索的な結果。未知問題での優位性の確定ではない |

`--routing` の既定値は `layerwise`、旧比較は `early_global`。`--kv-mode` は `eager`（既定）／`lazy`。`--tap` は `post_residual`（既定）／`pre_residual`。Tap既定値に科学的な優位性を仮定しない。

一括Pilotの学習既定値は `--initial-on 0.85 --exploration 0.05 --lr 1e-4 --cost-weight 0.02`。個別 `run.py train` の初期ON率既定値は0.95なので、以下の個別例では0.85を明記して一括実行と揃える。これらはデバッグ用の仮設定である。

実行ごとに新規の `runs/` 配下へmanifest、コマンド、ログ、JSON、必要なcheckpointを保存する。`--run-dir` で未使用の保存先を指定できる。検査の失敗、学習更新ゼロ、checkpointの不整合では後続へ進まない。更新ゼロは `NO_EFFECTIVE_UPDATE` として記録し、学習成功として扱わない。

## 2. 実装前提

| 項目 | 前提・制約 |
|---|---|
| モデル | Qwen/Qwen3-0.6B。実重みとTokenizerを完全なRevision SHAで固定 |
| 既定Revision | `c1899de289a04d12100db370d81485cdf75e47ca`。`--revision` で別の40桁SHAを指定可能 |
| Transformers | 4.57.3固定 |
| PyTorch | CPU検査環境は2.8.0+cpu。CUDA WheelはGPU環境に合わせて導入 |
| Attention | eager。SDPA、FlashAttention、torch.compileは対象外 |
| Cache | Transformers 4.57.3の `DynamicCache(config=model.config)`。Sliding／Static／Offload未対応 |
| Lazy再構成 | CPU／GPUとも `per_position_reference`。保存位置ごとに射影し、欠損入力の一括GEMMは行わない |
| Batch | 1のみ。異なる経路を持つ複数サンプルのまとめ実行は未実装 |
| Decode | 一度に1トークン。Prefillは全層実行。最初の出力トークンは全層Prefillで決まる |
| 精度 | CPU smokeはFP32。追加予測器はFP32で、入力を重みと同じdtypeへ変換する。GPU本体のBF16／FP16検証は環境ごとに行う |
| 本体の学習 | Embedding、全Block、最終正規化、LM Headは凍結 |
| 実行制御 | Python側の `item`／`tolist` 等による同期を含む参照実装。最適化済みServingではない |
| 外部資産 | 第三者モデル・データの利用条件はリポジトリのMITとは別 |

モデル固有の正規化・RoPE・Cache契約は[Transformers 4.57.3のQwen3一次コード](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3/modeling_qwen3.py)に依存する。他のバージョン・アーキテクチャへそのまま一般化しない。

CPUの再現用バージョンは [cpu-layerwise-tested.txt](../requirements/cpu-layerwise-tested.txt) を参照する。CUDA環境にCPU用制約をそのまま適用しない。

## 3. 個別の合成検査

```bash
pytest -q tests/test_qwen3_reference.py tests/test_experiment_cli.py

python experiments/qwen3/run.py verify \
  --model synthetic --device cpu --dtype float32 \
  --routing layerwise --tap post_residual --decode-steps 6 \
  --output results/layerwise_synthetic_verify.json

python experiments/qwen3/run.py smoke-train \
  --model synthetic --device cpu --dtype float32 \
  --routing layerwise --kv-mode lazy --tap post_residual \
  --rollouts 4 --max-new-tokens 7 \
  --checkpoint checkpoints/layerwise_synthetic_smoke.pt \
  --output results/layerwise_synthetic_smoke.json
```

`verify` は固定マスクReplayに加え、未学習の予測器が実入力から選ぶ経路についてもEager／Lazyを比較する。単に固定マスクを渡すだけでは、修正版の二入力・逐次判断が正しいかは検査できない。

`smoke-train` はランダム初期化の小型Qwen3を使い、**平均ON率の負値だけを人工報酬として**自己回帰生成、RLOO、最適化、凍結確認、checkpoint往復を通す。タスク品質を学習する実験ではない。保存先に既存checkpointがある場合は上書きを拒否するため、再実行時は別名を指定する。

## 4. 実重みの正確性検査

```bash
export QWEN_REVISION=c1899de289a04d12100db370d81485cdf75e47ca

python experiments/qwen3/run.py verify \
  --model Qwen/Qwen3-0.6B --revision "$QWEN_REVISION" \
  --device cuda --dtype bfloat16 --routing layerwise \
  --tap post_residual --decode-steps 6 \
  --output results/layerwise_real_verify_bf16.json
```

確認するのは、全ONとNativeの数値一致、実際に実行される層、初段Tapと第1MLPの呼出し、同一経路のEager／Lazy一致、欠損位置の整合である。全ONの一致だけでは層ごとの予測器を検証したことにならない。

実重みのFP32検査で欠損位置の一括射影による差が許容値を超えたため、現行Lazyは位置ごとに再構成する。変更するのは参照実装の計算形状であり、新しいCLIフラグは不要。`--kv-mode lazy` の結果には `lazy_reconstruction=per_position_reference` を記録する。[診断と検証結果](15_LAYERWISE_READINESS.md)。

暫定許容値はFP32の最大Logits絶対差2e-4、BF16／FP16は5e-2。FP32の閾値は今回の修正で緩めていない。後者は研究上確定した誤差保証ではない。超過はFAILとしてRoPE、正規化、Cache順序、数値誤差を調べる。許容値の変更理由を記録し、独立評価前に固定する。`verify` 失敗時の終了コードは2。

## 5. 実生成による学習と開発評価

```bash
python experiments/qwen3/run.py train \
  --model Qwen/Qwen3-0.6B --revision "$QWEN_REVISION" \
  --device cuda --dtype bfloat16 --routing layerwise \
  --kv-mode lazy --tap post_residual \
  --dataset data/pilot/train_multistep.jsonl \
  --epochs 1 --rollouts 4 --max-new-tokens 16 \
  --initial-on 0.85 --exploration 0.05 --cost-weight 0.02 \
  --checkpoint checkpoints/qwen3_layerwise_pilot.pt \
  --output results/qwen3_layerwise_train.json

python experiments/qwen3/evaluate.py \
  --model Qwen/Qwen3-0.6B --revision "$QWEN_REVISION" \
  --device cuda --dtype bfloat16 --routing layerwise \
  --kv-mode lazy --tap post_residual \
  --checkpoint checkpoints/qwen3_layerwise_pilot.pt \
  --dataset data/pilot/dev_multistep.jsonl --max-new-tokens 16 \
  --output results/qwen3_layerwise_dev.json
```

学習は各中間層の計算直前に行動をサンプルし、実際の生成経路で得た報酬を使う。同じプロンプトの複数Rolloutを同じ更新前パラメータで作る。[数理条件](02_ROUTER_TRAINING.md)。

現行の品質代理値は「完全一致0.8＋文字列類似度0.2」、費用は平均中間層ON率へのペナルティ。**GPU実測費用ではない。** 同品質で信号がないグループを更新から除く品質ゲートは選別バイアスを生じ得る。更新回数、品質信号、予測器の重み差、凍結状態を報告する。

単一トークンで答え終わる課題では、動的判断が品質へ影響する区間が不足する。添付の複数整数回答データも小規模デバッグ用であり、独立した本評価用データではない。開発評価の固定経路 `every_other`／`every_fourth` は簡易対照で、開発セットから探索した最良固定経路ではない。異なる回答長の生成時間を、そのまま同条件のGPU高速化として解釈しない。

### Checkpointの互換性

新規checkpointはschema 2として `head_architecture`、`routing`、`hidden_size`、層数、モデルID／Revision、Tapを保存する。主構成のタグは `layerwise_pre_state_v1`。評価ではこれらが一致しなければ拒否する。

旧一括予測は `--routing early_global` を明示して扱う。構造タグのない旧checkpointも、旧構成を明示した場合だけ読み込める。旧重みを二入力の層別予測器へ暗黙に転用しない。旧結果を再現する場合は、元のモデルRevision、Tap、データ、設定も揃える。

## 6. 時間計測とKV射影の比較

```bash
python experiments/qwen3/run.py bench \
  --model Qwen/Qwen3-0.6B --revision "$QWEN_REVISION" \
  --device cuda --dtype bfloat16 --routing layerwise \
  --decode-steps 32 --warmup 3 --repeat 10 \
  --output results/qwen3_layerwise_reference_wall.json

python experiments/qwen3/bench_kv_projection.py \
  --model-shape qwen3-0.6b --device cuda --dtype bfloat16 \
  --m-values 1,2,4,8,16,32,64,128 --warmups 5 --repeats 15 \
  --output results/qwen3_kv_projection_bf16.json
```

参照ベンチは同じトークン／マスクのReplayでCache方式の費用を比較する。固定マスクReplayでは学習済み予測器の全判断費用を測ったことにならない。層数削減、固定Replay時間、自己回帰生成時間、学習済み方策全体の速度を区別する。

KV射影MicrobenchmarkはGEMV／一括GEMM／KとVをまとめたGEMMの比較であり、Attention、RMSNorm、RoPE、Cache追加、品質を含まない。**一括GEMMはこの独立した最適化検討に残し、位置単位で補完する現行Lazy実行器と区別する。**一般の行列乗算理論を実装したものではなく、その理論から実GPUでの高速化を保証しない。

計測時はモデルSHA、HW、Driver、CUDA、クロックの固定有無、Backend、dtype、Batch、入力／出力長、Seed、Warm-up、反復数を記録する。中央値と範囲を報告し、未取得の項目は未取得と書く。

## 7. H/T/D/C/U

| 分類 | 判定条件 |
|---|---|
| H | 実状態を読む各層予測器が動作し、予測器だけを更新でき、同一経路でEager／Lazyが数値整合する |
| T | 合成構造の両Tapと両KV方式、層入力の介入検査、最小2本以上の独立Rollout、保存・再読込。次に固定Revisionの実重みで確認 |
| D | PASS：設定した数値・経路・凍結・更新条件を満たす。FAIL：一つでも違反。UNCERTAIN：モデル／環境未取得、測定不足。品質向上の判定は別 |
| C | 初段だけで全マスクを決める誤配線、全層実行の教師状態を使う誤り、log probabilityの勾配切断、位置ずれ、信号のない報酬 |
| U | 浮動小数点・Kernel・Backend、Seed、有限データ、CPU/GPU同期、クロック変動。数値検査から品質・速度の統計的不確かさは推定できない |

**ERROR CHECK：** 実行可能性のPASS、実重みの限定的な正確性、未知データの品質改善、GPU高速化は別の証拠を必要とする。旧Pilotは履歴資料、修正版の測定は[15](15_LAYERWISE_READINESS.md)として区別する。
