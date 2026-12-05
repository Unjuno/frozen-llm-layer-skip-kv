# 20｜CPU準備の再構築（2026-12-05）

**状態：PARTIAL_CPU_PREPARATION / GPU実験は保留。** 旧ローカルコミット `4b6464e` およびそのZIPは再取得できなかった。公開済みの `02ca31740c754cf4b45933136b99615bebc34c0f` を基点に再構築した独立の変更である。旧版の453件PASSや実モデル評価結果を、この版の検証結果として扱わない。

## 再構築済み

- `layerwise`（両入力）、`layerwise_current_only`、`layerwise_shared_only`、`layerwise_constant`。各層で逐次判断し、凍結本体・先頭と末尾の必須実行は変更しない。旧 `early_global` は残す。
- 四条件は同じテンソル形状・Dispatcherを使う。欠落入力をゼロ化する。名目上の保存パラメータ数は同じだが、有効自由度は両入力・単入力・定数で異なるため、完全な表現能力／計算費用の一致ではない。checkpointのアーキテクチャタグを条件ごとに分離した。
- GSM8K公式データを固定revisionから取得。正規化した質問の完全一致による重複は0件。Train 6705 / Dev 512 / Pilot 256 / Test 1319 の新しい固定分割を生成し、二度の生成結果が完全一致した。旧分割の再現とは主張しない。
- 明示的な最終行 `#### 数値` の数値一致を採点。書式の成立は独立の学習代理値であり、正答率ではない。Unicode U+2028等をJSONLの物理行として分断しない。
- 固定ハッシュでGSM8Kの分割を識別し、学習はTrainのみ、現行評価はDev/Pilotのみ許可。Testは両方で拒否。診断prefixの件数・使用行ハッシュを記録。これは通常実験の取り違え防止であり、改変や悪意のあるデータ投入の完全防止ではない。

## CPU検証

Python 3.12.3、torch 2.8.0+cpu、Transformers 4.57.3、OMP/MKL 1 thread指定、random tiny Qwen3 FP32・batch 1。全163件PASS（旧122件＋新41件）。新しい24条件（4 routing × 2 Tap × 3 KV方式）の数値検査・学習更新・凍結本体不変・checkpoint再読込がPASS。学習は人工的なコスト報酬での接続確認。GPU未使用。実モデルの品質・速度・実際のスキップ利益は未検証。生ログ・環境・ソースハッシュは `results/recovery_2026-12-05/` に保存。

## データ再生成（GPU不要）

上流：<https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c>（MIT）。配布元のバイト列を照合する。データそのものはこのコミットに含めず、生成コード・hashのみ保存する。

```bash
mkdir -p runs/gsm8k_source
base=https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c
curl -fL "$base/grade_school_math/data/train.jsonl" -o runs/gsm8k_source/train.jsonl
curl -fL "$base/grade_school_math/data/test.jsonl" -o runs/gsm8k_source/test.jsonl
curl -fL "$base/LICENSE" -o runs/gsm8k_source/LICENSE
python scripts/prepare_gsm8k.py --source runs/gsm8k_source --out runs/gsm8k_split
cmp data/gsm8k_recovery/manifest.json runs/gsm8k_split/manifest.json
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests
```

`run.py train` / `evaluate.py` の `--dataset` に対応する分割のパスを指定する。短い診断は `--limit-examples` で先頭件数を制限する。正式な成績とは区別する。`scripts/run_pilot.py` では `--train-dataset` / `--dev-dataset` / `--train-limit` / `--dev-limit` を使う。これらは接続手順であり本実験開始の承認ではない。

## 未復元・未検証（GPU移行前）

1. 実Qwen3による再構築版の全評価経路、実Tokenizer全件監査、現行コードでのKV費用再校正とLean証明書検査。
2. 学習の中断・再開（optimizer・RNG・位置）の一致、途中ログ管理、三つ以上の学習seedの比較固定、dev限定の最良固定経路選択。
3. 対応付き品質・固定長速度の正式な解析、最終Testの凍結manifestと明示的解除手順、統合の負例テスト。現行every_other/every_fourthは診断に留まり最良固定対照ではない。

以前の作業記録が回収できれば、同一性を検査して未復元分を補う。回収できない場合は新しい検証証拠を取得する。ここでは `PASS_CPU_PREPARATION_ONLY` を宣言しない。GPU・Testモデル評価は開始していない。
