# 21｜実験起動と記録（2026-12-06）

> **2026-12-06 追記:** [最新のCPU実モデルpreflight・採点修正・起動手順](22_CPU_PREFLIGHT.md)を優先する。固定Batched主実験にはLean再検査は不要。GPU開始はverify→preflight→nativeの順。下記は変更前の記録を含む。

**状態：起動・比較・記録の実装を準備。CPU構造検査PASS。GPU未使用。** 科学的な品質・効率の合格とは別。GPU上の数値・メモリ・実測検証を省略して学習を始めない。

## 実行可能な研究構造

従来の凍結backbone、各中間層の独立した二入力線形判定器、保留KVの一括射影を維持する。入力対照（両方、現在状態のみ、共有活性のみ、定数）×学習3 seed、共通の評価seed。実行器は参照Python実装である。新しい実験管理は `scripts/study_plan.py` と `experiments/qwen3/study.py` に分離した。

学習規模は固定Train先頭256、1024、4096、6705問。規模ごとに独立planを生成する（学習済みcheckpointの継ぎ足しではない）。既定は256問、Dev/Pilot各64問の探索的screening。正式なTestロックには全Dev512・全Pilot256を使う。GSM8Kのみで汎用LLMの結論は出さない。

全7,473件の非Testデータを固定revisionの実Tokenizerで監査した。参照回答token数中央値109–112、p95 221–231、最大453。生成上限512は参照長に基づく暫定値であり、モデルが生成を完了する保証ではない。生成打切り・正答率・書式成立率・実際のDecode回数・マスク・実行層比率を別々に保存する。

## CPUでの実績と保留

- 全169テストPASS（うち今回追加6件）。24条件の既存構造試験を含む。合成モデルで学習の途中再開と連続実行の重み・記録の完全一致を確認。
- 実Qwen3-0.6B、BF16、batch 1、CPU 2 threadsで2 Decode位置の数値replay PASS。6位置の最初の試行は45秒でtimeout。短い試行は全ON、固定6種、入力依存経路のlogit最大差0。最終の学習EOS/証跡変更以前の実行だが数値検査経路は変更していない。
- 実モデルnative CLIはDev1問、上限8 tokenで生成打切り、NATIVE_GATE_HOLD。実際の品質ゲートの合格は未確認。
- 12構成のplan生成、dry-run、CUDA明示許可なしの実行拒否を確認。公式Testモデル評価なし。
- 実モデルの十分な長さでの全工程、現行ソースでのKV再校正、Lean再検査、対象GPU上の数値・VRAM・速度測定は未完了。固定一括を既定とし、費用表plannerは別比較とする。GPU実行を承認したという意味ではない。

証拠： [results/readiness_2026-12-06](../results/readiness_2026-12-06/)。

## 環境準備（GPUを実行しない）

対象環境でPython 3.12、適切なPyTorch（参照版2.8.0）、Transformers 4.57.3を用意し、リポジトリ直下で `python -m pip install -e '.[test]'` を実行。CPUテスト用とCUDA用のPyTorchは同じバージョンでも別ビルド。GPU種類・ドライバ・CUDAバージョン・VRAMを記録し、同じ計測環境で比較する。

[20](20_RECOVERY_PRE_GPU.md) のコマンドで公式データを再生成する。モデルのrevisionは `c1899de289a04d12100db370d81485cdf75e47ca`。CPU環境でplanの作成だけなら実モデルをロードしない。

```bash
python -m scripts.study_plan plan --data runs/gsm8k_split \
  --run runs/study_256 --device cuda --dtype bfloat16 \
  --train-size 256 --dev-limit 64 --pilot-limit 64
python -m scripts.study_plan execute --plan runs/study_256/plan.json \
  --stage train --slot layerwise-20261206 --dry-run
```

## 対象GPUの用意と実験開始を明示的に決めた後

以下は将来の手順。今回実行していない。

1. 同じplanで `--stage verify --allow-gpu` を実行。6位置の数値gateと結果hashを確認。別途VRAM実測・固定長benchmark・必要なら対象GPU上で費用表を再校正する。gate未達なら止める。
2. `--stage native --allow-gpu`。Devに対して、正答率20%以上・最終数値形式75%以上を暫定成立条件とする。未達はHOLDで、学習を開始しない。
3. `--stage train --slot layerwise-20261206 --allow-gpu` など、planに登録された12スロットについて実行。中断後、同じplanとスロットで保存済みgroup境界から再開。ソース・データ・設定・backendの同一性を確認し、異なる環境でのbitwise一致を保証しない。
4. `--stage select --slot ... --allow-gpu`。Devだけで閾値（0.3, 0.5, 0.65, 0.8, 0.9, 0.95）および固定maskを選ぶ。固定maskは20–22層実行の等間隔・前寄り・後寄り候補。実行中間層比率0.80±0.05の範囲で比較し、動的候補と固定候補の差が0.05以内であることも要求する。候補なしはHOLD。
5. `--stage pilot --slot ... --allow-gpu`。選択済み設定で独立Pilotを評価し、固定長32 Decode位置の対応時間計測も別に記録。自然生成の長さが違う時間を直接高速化と解釈しない。
6. 全12件が完了したら `--stage analyze`。固定3学習seedの同一prompt対をbootstrapする。二入力対current-onlyを主要比較、固定・nativeとの差を併記。費用代理量の一致は実時間やFLOPsの厳密な一致ではない。
7. 学習規模拡張は新規planで行う。最終Testを行う場合、全Dev/Pilotを用いた12スロットの有望結果を再検査し、`--stage freeze-test` でcheckpoint・選択結果・plan・ソース・Pilotのhashを固定する。各 `--stage test --slot ... --allow-gpu --confirm-test <lockのSHA256>` でのみ全Testを実行できる。`--stage analyze-test --confirm-test ...` は全12件の完了を要求する。通常の学習・評価CLIではTestは引き続き拒否する。

実行結果の保存先は指定runディレクトリ。失敗したstageを上書きして成功扱いにしない。計画内の仮定（予算、報酬、閾値、データ分布、seed数）を変更する場合は別の計画として管理する。

## 判定の限界

3 seedのprompt bootstrapは、その固定したseedに条件づけた推定である。母集団のseed不確実性や汎用性を保証しない。主要比較の下限が0を超え、native・固定に対する非劣性幅2ポイント、同一の実行層比率を満たすときのみ有望なPilotとする。今回その判定を行う実データは取得していない。学習コスト項は実行層比率の代理値でありGPU実測時間ではない。
