# 22｜GPU実験に入るためのCPU側の検証（2026-12-06）

## 目的と状態

凍結Qwen3への各層二入力線形予測器と、保留したKVの一括補完という主構成を維持する。実験開始に必要なCPU側の実装・接続・数値検査に集中する。**GPUは実行していない。公式Testは未使用。**

主実験は固定チャンクのBatched方式。過去のLeanによる有限費用表の最適性検査は任意のplanner比較に限る。今回の起動・学習・品質評価には不要であり、Lean再検査やplanner再校正を開始条件にしない。GPUでplannerを比較する場合だけ、その環境で別に校正する。

## 実モデルの検証

Qwen3-0.6B、revision c1899de289a04d12100db370d81485cdf75e47ca、CPU AMD EPYC 9254、BF16、Batch 1、PyTorch 2.8.0+cpu、Transformers 4.57.3、eager Attention、4 threads、クロック未固定。

| 検査 | 実際の結果 | 主張の範囲 |
|---|---|---|
| 全CPUテスト | 196/196 PASS | 合成モデル・ロジック・比較・再開・誤実行防止 |
| 6 Decode位置の数値検査 | 6固定マスクと入力依存経路で最大logit差0 | 同一経路の数値整合性 |
| 長い保留区間 | 入力250 token、511 Decode位置、全26中間層で510位置保留後に再実行、13,260位置のKV補完、最大チャンク128 | 最終KV・3箇所のlogit最大差0、位置・被覆・マスク一致。全経路の誤差保証ではない |
| 元モデルの自由生成 | Dev先頭3問・512上限、修正後の採点で2正解/3、明示最終数値3/3 | 採点不具合の診断。完全なDevゲートの合格ではない |
| 実重み学習 | Train先頭1問、2 rollout（512、103生成token）、追加53,274パラメータ、更新1回、保存成功 | .95初期ON・.01探索という診断条件。2軌跡とも誤答、書式代理報酬の差による更新。品質向上ではない |
| 保存済みhead再読込 | Dev1問でnative・learned・fixedを生成、短い対応計測も実行 | 動的・固定はいずれも誤答かつ上限到達。予算を揃えた比較ではない |
| 最終版の時間計測経路 | nativeが実際に生成した同一prefix 8 Decode位置・対応1回 | 配線確認。速度改善の証拠ではない |

実モデルの長区間検査はCPUで全工程が通った。実GPUでは同一検査を行い、GPU allocator peak・実際の空き容量を記録する。これは最悪時VRAMの保証ではない。学習時のメモリ・生成速度・データ規模全体の学習結果は実際の対象機器で観測する。

## 修正点

1. **採点:** 上流参照は従来通り厳格な #### 数値。生成側は行末の明示された最終回答（####、独立した数値の boxed、Final answer: などの限定書式）も許容する。任意の末尾数値や複数候補は抽出しない。元モデルが正解135を boxed{#### 135} と出していたのに、旧採点で誤答になったことを確認した。最終3問は同じ出力を再採点した値であり、独立した評価ではない。
2. **学習時メモリ:** 全rolloutの計算グラフを一度に保持する代わりに、各軌跡のlog-prob勾配を取得して解放し、RLOOの同じ係数で結合してからclip/AdamWを1回行う。4入力条件で既存のjoint autogradと許容誤差内で一致。全体メモリの最悪時保証・GPUでの高速化は主張しない。
3. **比較:** 定数入力は学習済み層別バイアスの順位により決定的にtop-kを選び、20/21/22中間層という固定予算で比較する。その他のルータは従来の有限閾値候補。固定maskも有限候補内の選択であり、全組合せ最適とは主張しない。
4. **測定:** 同一native生成prefixの固定長replayを、native/learned/fixedで比較する。短すぎるnative出力は欠測として記録。実行層比率・KV補完件数・保留量も記録し、GPU実行時だけallocator peakを取得。生成長が違う自由生成の時間を高速化と解釈しない。
5. **観測:** status stageは保存済みgroup境界から進捗・更新・誤答・品質代理・生成token数・実行層比率をCPUで読む。GPUやモデルを実行しない。

## 実験の開始手順

データ取得・依存環境は[21](21_EXPERIMENT_LAUNCH.md)に従う。以下はGPUが準備され、ユーザーが実行を明示的に認めた後の手順。

~~~bash
python -m scripts.study_plan plan --data runs/gsm8k_split \
  --run runs/study_256 --device cuda --dtype bfloat16 \
  --train-size 256 --dev-limit 64 --pilot-limit 64
P=runs/study_256/plan.json

# GPUを使用しない。登録された実験と状態を表示
python -m scripts.study_plan execute --plan "$P" --stage status
python -m scripts.study_plan execute --plan "$P" --stage preflight --dry-run

# GPU使用を明示的に認めた後だけ
python -m scripts.study_plan execute --plan "$P" --stage verify --allow-gpu
python -m scripts.study_plan execute --plan "$P" --stage preflight --allow-gpu
python -m scripts.study_plan execute --plan "$P" --stage native --allow-gpu
# 上記の3つが通ったら最初の学習。残りのslotはstatusまたはplan.jsonで確認
python -m scripts.study_plan execute --plan "$P" --stage train \
  --slot layerwise-20261206 --allow-gpu
python -m scripts.study_plan execute --plan "$P" --stage status
~~~

GPUの数値検査・長区間検査・native品質ゲートが成立しなければ止める。nativeの暫定条件はDev正答率20%以上、明示最終数値抽出率75%以上。HOLDは手法や設定の問題を切り分ける信号であって、実験成功とみなさない。学習量の拡張256/1024/4096/6705と12スロット比較、選択、Pilot、公式Testロックは21の手順に従う。

## 結論の範囲

起動前の実務的なCPU検査を完了し、固定Batchedを使う研究実験を開始する準備を整えた。GPU上の合格と本実験結果は未取得。完全なDev/Pilot、3 seed、全データ量の科学的比較をCPUで先取りしたわけではない。今回の実モデル診断では動的方式の品質優位は確認できていない。

証拠：[実行記録](../results/cpu_preflight_2026-12-06/manifest.json)。学習済みheadの巨大なraw診断ログ・ローカルcheckpointは作業環境に保存し、公開リポジトリには要約・hash・実験コードを記録した。
