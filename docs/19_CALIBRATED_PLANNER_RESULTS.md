# 19. 校正済み分割plannerの実装・検証結果

> 測定日：2026-12-05 JST。開始時のmainは5098c3bc0059a88448c42b333a1bcc16e653c899。測定対象の作業版は各JSONのソースSHA256で固定し、[検証manifest](../results/mathematical_kv_2026-12-05/validation_manifest.json)で現行ソースとの一致を記録する。

## 1. 結論

**実装・数学的検査・実環境での数値検査は完了した。固定batchedへの追加の実時間改善は、今回の制約なしCPU比較では確認できない。** 主構成の二入力・層別・逐次routerは維持した。既定動作はprofileなしの固定batchedで、calibrated plannerは明示指定して比較実験に使う。

- Pythonの全122テストPASS。小さい費用表の全分割列挙との照合、改ざん証明書、非均等分割のCache順序、環境不一致、CLI/checkpointを含む。
- 実Qwen3の26中間層・サイズ1〜32、合計832候補が校正数値ゲートPASS。校正入力上のK/V最大差は0。
- 別入力・別測定の保留1/4/16/32件でも、同じforced routeでlogits・完成済みKVの差0。性能の事前判定は4条件ともUNCERTAIN。
- workspaceモデル予算400,000 bytesの16-token検証は6固定経路と実head選択でPASS。headはランダム初期値であり、学習済み品質の証拠ではない。
- Lean 4.19.0で一般定理と実測2証明書を検査。容量制約付きの例で、最大サイズ優先と異なる最適分割を確認した。

有限費用表の最適性と実行器の検査であり、方策学習の大域最適性、初段参照の品質上の優位、GPU高速化、新規性を実証した結果ではない。

## 2. 実装の対応

| 構成 | 実装 |
|---|---|
| 実行器 | [qwen3_reference.py](../src/frozen_skip/qwen3_reference.py)：planned分割、校正と同じ射影/copy関数、最終1回append |
| 最適化器 | [kv_planner.py](../src/frozen_skip/kv_planner.py)：整数費用DP、独立下界/被覆/達成検査、runtime binding |
| 校正 | [calibrate_kv.py](../experiments/qwen3/calibrate_kv.py)：実OFF入力、全層候補、数値admission、raw時間、workspace内訳 |
| 比較 | [bench_kv_planner.py](../experiments/qwen3/bench_kv_planner.py)：別入力、cache/logit検査、paired全体時間、chunk-loop残差 |
| 学習・評価 | run.py / evaluate.py / run_pilot.py：profile・予算・horizon・objectiveを伝搬し、checkpointへ実行設定を保存 |
| 形式検査 | [formal](../formal/README.md)：一般命題、無制約/予算付き実測証明書、偽証明書の拒否 |

初段Attentionの再計算、全層ゲートの一括判断、過去のOFF位置のAttention/MLP再実行は追加していない。研究の中心は[01](01_FOUNDATIONS.md)・[11](11_SHARED_ACTIVATION_ROUTING.md)の各層の二入力予測器である。

## 3. 測定条件

| 項目 | 条件 |
|---|---|
| 実モデル | Qwen/Qwen3-0.6B、28 blocks、26中間層 |
| 固定revision | c1899de289a04d12100db370d81485cdf75e47ca |
| CPU | Intel Xeon Platinum 8573C、AVX512 |
| Clock | 固定なし。前後snapshotは2,300 MHz。全反復中の周波数を保証しない |
| Runtime | Python 3.12.16、Torch 2.8.0+cpu、Transformers 4.57.3 |
| Threads | intra-op 1、inter-op 9、OMP/MKL 1 |
| 演算 | CPU BF16、eager Attention、標準RoPE、DynamicCache、autocastなし |
| Batch | request batch1、decodeは1位置ずつ |
| 入力 | 校正prompt26位置。比較prompt24位置。比較側は非先頭token IDを11ずらすcontrolled replay |
| 経路 | 全中間層OFFのburst→全ON復帰。比較は1 cycleと未消費末尾2位置 |
| 校正 | 全整数サイズ1〜32、出力容量32、offset0、2 warmups＋11反復/サイズ/層 |
| 全体比較 | 2 warmups＋7反復。lazy/fixed/plannedの順序を反復ごとに乱択 |
| Seed | 20261205。mode order/bootstrap seedは決定的に派生 |
| 時間範囲 | Decode中の保存、router probe、packing、射影、copy、Cache追加、Python制御。load/prefill/profile bindを除外 |
| 数値閾値 | BF16絶対誤差0.05、相対誤差0。FP32合成モデルは絶対0.0002 |
| 品質の範囲 | fixed valid token IDsのcontrolled replay。自然生成のタスク正解率を測定しない |

入力token hash、マスクhash、実行順序、raw時間、精度flags、Torch build、出力strideをJSONに保存する。GPUではCUDA対応の環境で再校正する。CPU wheelをdeviceフラグだけでGPU対応へ変更することはできない。

## 4. 制約なしの実モデル比較

固定batchedのcapは128、plannerには測定済み1〜32を許可した。保留1/4/16/32件の全26層で、選んだ分割は**全保留を1チャンク**だった。今回は異なる分割による追加利益が生じる条件ではなかった。

| 保留件数 | Decode位置数 | Lazy中央値 s | 固定一括中央値 s | Planned中央値 s | Plannedのp10–p90 s | 性能判定 |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 4 | 0.431169 | 0.429246 | 0.422866 | 0.412930–0.475844 | UNCERTAIN |
| 4 | 7 | 0.667016 | 0.601800 | 0.640088 | 0.583401–0.659830 | UNCERTAIN |
| 16 | 19 | 1.745011 | 1.290077 | 1.370014 | 1.282966–1.439604 | UNCERTAIN |
| 32 | 35 | 3.046425 | 2.256576 | 2.442980 | 2.303802–2.652552 | UNCERTAIN |

中央値の比と、各反復で比を作ってから取った中央値は別の統計量である。性能判定には後者を使う。以下はplannedを固定batchedで割った値で、1未満がplannedの短縮を表す。

| 保留件数 | paired比中央値 | 探索的95%区間 |
|---:|---:|---:|
| 1 | 0.9641 | 0.9475–1.0934 |
| 4 | 1.0876 | 0.9354–1.0927 |
| 16 | 1.0276 | 0.9200–1.0944 |
| 32 | 1.0713 | 0.9816–1.1402 |

区間は7組に対する2,000回のpercentile bootstrap。反復の順序相関やclock変動を完全に扱えず、95% coverageを保証するものではない。事前条件の「区間上端0.95未満」を満たす条件はなかった。悪化側の中央値もあり、plannerの実機優位を主張しない。

原データ：[bench_real_bf16.json](../results/mathematical_kv_2026-12-05/bench_real_bf16.json)。直前の固定batched最適化の測定は[16](16_POOLED_KV_OPTIMIZATION.md)で、cycle数・prompt・測定時点が異なるため今回と直接混ぜない。

## 5. 費用モデルのずれ

層index1についてplanned chunk loopを別途計時した。output-copyまで含め、出力確保・最終appendを除く。全体Decode時間から残差を逆算していない。

| 保留件数 | 予測平均 ms | 観測平均 ms | 相対残差 |
|---:|---:|---:|---:|
| 1 | 0.973300 | 0.856866 | -11.96% |
| 4 | 1.701534 | 1.235759 | -27.37% |
| 16 | 2.011423 | 1.844164 | -8.32% |
| 32 | 2.956852 | 3.145135 | +6.37% |

校正時と別時点の平均費用の差は無視できない。条件付き平均の不変性は未確立であり、Leanの最適性が実時間最適性へ移る条件を確認できていない。

層1・サイズ4の校正は平均1.701534 ms、中央値1.163103 ms、範囲0.922461–6.807272 ms。同じ上記HW/clock/batch条件でも11回の平均が大きな観測値に影響される。平均を選ぶ数学的理由と、平均を精確に推定できたかは別問題である。都合の悪い観測値を除外したり、性能判定が良くなるまで反復したりしていない。

## 6. 容量制約への適応

同じ層1の費用表を、チャンクworkspaceモデル予算400,000 bytesで制限すると、サイズ1〜7だけが許可される。

| 32位置の計画 | 整数平均費用の和 ns | 扱い |
|---|---:|---|
| 最大サイズ優先 [7,7,7,7,4] | 7,067,662 | 実行可能だが表内では非最適 |
| DPの選択 [7,7,7,6,5] | 6,570,579 | 費用表内の最小値としてLean検査済み |

差は497,083 ns、約7.03%。**費用モデル上の差であり、実時間が7.03%短くなったという結果ではない。** 校正表の小標本誤差が順位へ影響し得ることは前節の通り。

予算付き証明書：[certificate_real_layer1_m32_budget400k.json](../results/mathematical_kv_2026-12-05/certificate_real_layer1_m32_budget400k.json)。無制約側は[certificate_real_layer1_m32.json](../results/mathematical_kv_2026-12-05/certificate_real_layer1_m32.json)で、選択[32]・2,956,852 nsを検査した。

### 6.1 実際の経路の検査

6固定経路を16位置ずつ検証した。さらに初段活性＋pre-layer入力を使うランダムheadで416判断を行った。両方ともeager参照とのlogit差0、mask一致。6経路の逐次参照ゲートも維持した。

原データ：[verify_real_bf16_budget400k.json](../results/mathematical_kv_2026-12-05/verify_real_bf16_budget400k.json)。headは学習済みではなく、機能検証用である。

### 6.2 予算付き32位置の独立比較

固定batchedのcapも7へ揃え、同じ宣言workspaceモデル予算内の比較にする。その他は§3と同じ、2 warmups＋7反復。

| 保留件数 | Decode位置数 | Lazy中央値 s | 固定一括中央値 s | Planned中央値 s | Plannedのp10–p90 s | 性能判定 |
|---:|---:|---:|---:|---:|---:|---|
| 32 | 35 | 3.530863 | 3.350740 | 2.927593 | 2.598181–3.626063 | UNCERTAIN |

数値判定：PASS。最大logit差 0.0、最大Cache差 0.0。性能判定は **UNCERTAIN**。paired比中央値は0.9849、探索的95%区間は0.8655–1.1390。層1の実際の分割は **[7, 7, 7, 6, 5]**。この結果も同一経路の比較であり、生成タスク品質の測定ではない。

層1のchunk loopは予測平均6.570579 ms、観測平均10.193360 ms、相対残差+55.14%。費用モデルの実時間への適合は、この制約付き条件でも確立していない。

宣言したチャンクworkspaceモデル内の検証であり、総プロセスメモリが400,000 bytesという意味ではない。

原データ：[bench_real_bf16_budget400k.json](../results/mathematical_kv_2026-12-05/bench_real_bf16_budget400k.json)

最初の予算付き時間計測は実行handleと結果artifactを回収できず、終了原因・終了コードは不明。その試行の値を使わず、ログ保存付きで同一設定を再実行し、終了コード0を確認した。[実行記録](../results/mathematical_kv_2026-12-05/bench_budget400k_execution.json)・[ログ](../results/mathematical_kv_2026-12-05/bench_budget400k.log)。

## 7. 形式検査と負例

Lean 4.19.0、Stdのみ、warnings as errorsで検査。主要定理の依存公理はpropextとQuot.sound。sorry、admit、追加公理、native_decideで穴を埋めていない。

一般定理は完全被覆、行の順序、費用下界と達成する列の最適性、加法モデル間の一様誤差を仮定した費用差上界を扱う。実測を埋め込んだ例は**層index1・保留32件の2予算**で、全26層を個別にLean検査したとはしない。runtimeでは全層の表と各初回要求の列をPython checkerで検査する。

Bellman辺を壊す、被覆を失わせる、実行可能だが高費用のgreedy列を最適だと偽る、という負例は拒否された。Python/PyTorch全体、総RAM/VRAM上限、実GPU時間、router品質の証明は含まない。

[lean_validation.json](../results/mathematical_kv_2026-12-05/lean_validation.json)・[lean_check.log](../results/mathematical_kv_2026-12-05/lean_check.log)。完全な変数表・証明は[17](17_MATHEMATICAL_KV_PLANNER.md)と[formal README](../formal/README.md)。

## 8. 合成モデル・回帰検査

ランダム初期化の小さいQwen3構造、CPU FP32、batch1、同じCPU/thread/clock設定。中間層2つ、サイズ1〜32、2 warmups＋11校正反復。比較backlog1/2/4/8/16/32、2 cyclesと末尾2位置、2 warmups＋7反復。

全6条件で数値PASS。最大logit差は1.1920929e-07、絶対閾値0.0002以内。合成モデルの性能を実モデル品質やGPU速度へ外挿しない。

原データ：[profile_synthetic_fp32.json](../results/mathematical_kv_2026-12-05/profile_synthetic_fp32.json)・[bench_synthetic_fp32.json](../results/mathematical_kv_2026-12-05/bench_synthetic_fp32.json)・[pytest.log](../results/mathematical_kv_2026-12-05/pytest.log)。実モデルのraw校正は[profile_real_bf16.json](../results/mathematical_kv_2026-12-05/profile_real_bf16.json)。

## 9. H / T / D / C / U

| 項目 | この測定での適用 |
|---|---|
| H | 宣言環境・backlogでplannedのpaired比中央値が固定方式の0.95未満、数値条件も満たす |
| T | 校正とは別入力・時点、2 warmups、最小7組の固定反復。有利な途中結果で止めない |
| D | 数値不適合は性能無効。数値PASSかつ区間上端0.95未満で性能PASS、下端1.05超で性能FAIL、その他UNCERTAIN |
| C | 同じ分割なら利益がない、copy/制御費用の増加、校正雑音、cache/allocator、入力条件、GPU kernelによる順位変化 |
| U | timer、clock、順序相関、shape、入力分布、11校正/7比較の標本誤差。一様誤差限界は未実証 |

### 判定式と変数

| 記号 | 意味 | 単位 | 定義・範囲・前提 | 型 |
|---|---|---|---|---|
| \(g\) | 数値・経路条件を全て満たしたか | 1 | logit/KV誤差、Cache長、pending数、maskの全条件 | 真偽値 |
| \(L_R,U_R\) | paired時間比の探索的区間の下端・上端 | 1 | planned/fixed中央値の再標本化。非負で下端は上端以下 | 実数スカラー |
| \(D\) | 性能判定 | 1 | 下式。学習品質の判定ではない | カテゴリ値 |

\[
D=\begin{cases}
\mathrm{INVALID\_NUMERIC},&g=\mathrm{false},\\
\mathrm{PASS},&g=\mathrm{true}\ \text{and}\ U_R<0.95,\\
\mathrm{FAIL},&g=\mathrm{true}\ \text{and}\ L_R>1.05,\\
\mathrm{UNCERTAIN},&\text{otherwise}.
\end{cases}
\]

時間比は秒同士の比なので無次元、閾値との比較は次元整合する。判定式自体が区間のcoverageを保証するわけではない。

合成標準不確かさとcoverage係数は未算定。drift・timer等の成分と相関を独立評価していないため、単に係数2を掛けて保証付き区間とはしない。計算式と変数・前提は[17 §7.1](17_MATHEMATICAL_KV_PLANNER.md)。

## 10. 実験への適用

[Runbook](13_EXPERIMENT_RUNBOOK.md)の校正→比較→verify→既存pilotへのprofile指定を実行できる。照合対象の環境項目に不一致があればbindingが拒否するので、その環境で再校正する。固定方式は比較対象として保持する。

採用判断は、**追加plannerを性能改善済みの既定方式へ変更しない**。別機器・別予算で候補を比較し、品質・数値・時間がそれぞれ合格した条件で採用する。残る主要課題はGPUでの検証と、current-only・constant-input・最良固定経路に対する二入力routerの品質比較。

先行研究は方法節25本と概要のみ3本を[18](18_PRIOR_ART_APPLICABILITY.md)に整理。組合せ最適化、計算機アーキテクチャ、数値解析・計測、形式手法の知見を、どこまで実装へ適用したか明記している。

## ERROR CHECK

- 同一forced route間の一致を、denseモデルとの出力一致へ置き換えていない。
- 校正PASS・Lean PASS・性能UNCERTAINを分けた。
- 費用表の約7%差を実時間の短縮と呼んでいない。
- 全体時間中央値、paired比中央値、予測平均、経験分位点を混同していない。
- workspaceモデル400,000 bytesを総メモリ上限としない。
- 旧実験・別cycle/promptの値を今回の独立反復へ混ぜていない。

## 次に考える問い

容量制約下で分割の費用差が現れても、校正表自体の推定誤差は大きい。候補数を増やすことと、各候補の測定精度を上げることのどちらが、実時間短縮に効くか。

## 50字超要約

実測費用・独立証明書・Lean・実経路の数値検査を接続した。費用表内の最適性は確認できたが、制約なしCPUでは固定一括への追加高速化を確認していない。予算付き非均等分割も別途検証し、モデル内の改善と実時間の改善を分けて記録する。
