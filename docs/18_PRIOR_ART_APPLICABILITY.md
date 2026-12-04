# 18. 現行仕様に対する先行研究・適用範囲台帳

> 調査基準日：**2026-12-05（Asia/Tokyo）**。現行仕様は [01](01_FOUNDATIONS.md)・[11](11_SHARED_ACTIVATION_ROUTING.md)、有限最適化の定義・変数表・証明・H/T/D/C/Uは [17](17_MATHEMATICAL_KV_PLANNER.md)、形式証明の信頼境界は [formal](../formal/README.md)。旧 [台帳](PRIOR_ART_AND_ATTRIBUTION.md) は設計変更前の記述を含む履歴として保存する。

## 1. 結論と調査対象

**確認した事実：** 凍結モデルへのrouter追加、線形ゲート、トークン単位の動的深さ、履歴と現在状態の併用、残差からのKV再構成、実測費用に基づく実行計画、有限DPはいずれも先行例がある。これらの単独の採用、または単なる組合せを新規性の証明としない。原典と適用境界を本章に対応づける。

**現行の対象：** 第1Attentionの活性を共有し、各中間層に置いた別々の線形headが、それと**自分の層を計算する直前の実状態**からON/OFFを逐次判断する。元モデルは凍結し、最初と最後のブロックは実行する。OFFは恒等写像であり、過去のOFF位置のAttention/MLPを後から全部実行する構造ではない。[実装](../src/frozen_skip/qwen3_reference.py)と[仕様](11_SHARED_ACTIVATION_ROUTING.md)を参照。

**今回の最適化対象：** 次のON時点ですでに観測されている、その層の保留入力を何件ずつ射影するか。同じ層の保存入力を元位置順に束ね、その層自身のnorm・K/V射影・K norm・RoPEを実行し、Cacheへ一度追加する。未来のON位置を知るoracleではない。層間の早期補完・保持期限・方策そのものの最適化は別問題である。[17](17_MATHEMATICAL_KV_PLANNER.md)

**未検証の研究仮説：** 初段Attention参照が、現在入力のみ／学習済み定数入力のheadに対して、同等の品質・パラメータ・実行予算で追加的な情報価値を持つか。その経路で生じる保留KVを正しく束ねたとき、実時間にも利益が出るか。後者の実行器改善を、前者のrouterの新規性に置き換えない。

### 1.1 確認範囲の読み方

| 表示 | 意味 |
|---|---|
| **方法節確認** | 原著全文を取得し、記載した方法・実験・制約の節を読んだ。全付録の精査、著者コードの再現、独立追試を意味しない |
| **概要のみ** | 一次要旨または著者・出版元の公式概要まで確認。方法詳細や実装保証の根拠には使わない |
| **実装対応** | 既知原理と今回の独立実装との対応。原著実装そのものの移植を意味しない |
| **比較・将来** | 実験上の対照または将来候補。実装済みとは扱わない |

以下は**routing 11本、KV 6本、追加systems 8本の計25本を方法節まで確認**し、概要のみの3本を別掲したもの。KVPRはrouting側の要旨調査に加えsystems側で方法節を確認したため、その範囲を統合した。CAPTURE・AnchorKV等を重複計数しない。各項目は原著の短い要約と本研究への判断を分け、他論文の性能値を本研究の測定値として転載しない。

## 2. Routing・残差接続の近接研究

### R01. Router-Tuning — He et al.

- **原典・確認：** [arXiv:2410.13184v4](https://arxiv.org/html/2410.13184v4)（2025-04-06）、§§3.2–3.4・§5.2、**方法節確認**。正式題名 *Router-Tuning: A Simple and Effective Approach for Dynamic Depth*。EMNLP 2025、DOI [10.18653/v1/2025.emnlp-main.99](https://doi.org/10.18653/v1/2025.emnlp-main.99)。
- **手法・依存：** 現在の層入力にsigmoid-linear routerを付け、閾値とSTEで学習する。凍結backbone上でrouterを学習し、Attention・MLP・block等を対象にする。**トークン単位と系列単位の両方**がある。
- **使う点／境界：** 現在入力のみの線形routerを強い比較対象とする。凍結・線形・token-wise・恒等bypassは新規性にならない。KV削減を報告するが、本研究の全prefix・own-layer・遅延補完契約と同一とは確認していない。
- **採用状態：** 線形制御の原理参照。原著STE学習の再現は未実装。今回のheadは初段参照も使い、学習は生成軌跡のRLOOである。

### R02. FlexiDepth — Luo, Wang, Yan

- **原典・確認：** *Adaptive Layer-skipping in Pre-trained LLMs*、[arXiv:2503.23798v3](https://arxiv.org/html/2503.23798v3)（2025-10-08）、COLM 2025。§§2.1–2.4・§3.6・§4、**方法節確認**。
- **手法・KV：** 現在のhiddenからMLP routerがtoken-wiseにblockを選ぶ。凍結backboneにrouterとskip adapterを学習し、LM損失と層使用ペナルティを用いる。OFFでもその層自身のK/Vを即時計算する。
- **使う点／境界：** eager Project-Onlyと文脈保持の比較原理。**Linear Router・No Adapter・No KV Cacheの各アブレーションが存在する。** その失敗結果は当該モデル・学習条件に限る。§4は実装上のwall-clock高速化未達を明示する。
- **採用状態：** own-layer eager KVは本研究の参照実装にもある。adapter・MLP router・原著学習法の再現は未実装。

### R03. HeRo — Lin, Wan, Wang

- **原典・確認：** *Do Dynamic Routers Need Memory? HeRo: History-Aware Routing for Efficient LLM Inference*、[arXiv:2609.08189v1](https://arxiv.org/abs/2609.08189v1)（2026-09-08、preprint）。“Router Computation”“HeRo Router”“Training Objective”、**方法節確認**。
- **手法・KV：** Attentionは毎層実行し、FFNとadapterを選ぶ。現在のAttention後hidden、深さ進行、完了済み残差変化、先行routing scoreを深さ方向のlinear-attention memoryにまとめる。backboneは凍結し、head・memory・encoder・adapterを学習する。通常のKVが残る。
- **使う点／境界：** 履歴の因果的read-before-writeと、current-only対history付きの対照。**履歴＋現在状態一般は既知**。固定初段参照は更新され続けるmemoryと同一でなく、FFN-onlyの結果もwhole-blockへ直結しない。
- **採用状態：** 比較・将来候補。履歴memoryやadapterは追加していない。

### R04. GateSkip — Laitenberger et al.

- **原典・確認：** *What Layers When: Learning to Skip Compute in LLMs with Residual Gates*、[arXiv:2510.13876v3](https://arxiv.org/html/2510.13876v3)（2026-02-07）、ICLR 2026。§§3.1–3.4・§4.4、**方法節確認**。
- **手法・KV：** pre-module hiddenからsigmoid-linear gateを計算し、module出力を残差へ加える前に重み付けする。既定はvector gate・backbone共同学習。**凍結した学習済みbackboneでgateのみ学習するアブレーションもある。** OFF位置のKVは下の層から上へコピーする。
- **使う点／境界：** denseに近い初期化、scalar/vector、共有/層別、whole-blockの比較。凍結設定がないという対比は誤り。上層へのKVコピーはown-layer射影と異なる意味論である。
- **採用状態：** 比較候補。連続的出力scale・他層KVコピー・backbone共同学習は採用していない。

### R05. DiffSkip — Luo, Wang, Yan

- **原典・確認：** *DiffSkip: Differential Layer Skipping in Large Language Models*、[Findings ACL 2025 PDF](https://aclanthology.org/2025.findings-acl.377.pdf)、DOI [10.18653/v1/2025.findings-acl.377](https://doi.org/10.18653/v1/2025.findings-acl.377)。§§2.1–2.2、pp.7221–7224、**方法節確認**。
- **手法・KV：** 同じ層のAttention入出力差をMLP routerへ与え、その後のFFNを予測する。routerとskip adapterのみ学習し、元モデルは凍結。Attentionが先に完了するためKVは通常通り存在する。
- **使う点／境界：** すでに得られるAttention信号を再利用する対照。「Attention由来のrouting信号」は既知。対象層のAttentionを実行後にそのAttentionをskipする判断へ転用しても、計算は節約できない。
- **採用状態：** 比較候補。現行headの入力は同層Attention差ではなく、共有初段活性と実際のpre-layer hiddenである。

### R06. DeepCrossAttention（DCA）— Heddes et al.

- **原典・確認：** *DeepCrossAttention: Supercharging Transformer Residual Connections*、[arXiv:2502.06785v2](https://arxiv.org/html/2502.06785v2)（2025-07-23）。§§3.1–3.2・§5/Table4、**方法節確認**。[ユーザー提示のGoogle Research記事](https://research.google/blog/supercharging-transformer-residual-connections/)の原論文。
- **手法・依存：** 過去の層出力を入力依存で混合し、Q/K/Vに異なる層間表現を与える。moduleと混合パラメータを共同最適化する。**§5/Table4は学習済みモデルへの後付けと追加学習を実験している。**
- **使う点／境界：** 深さをまたぐ情報源と、初期関数を保持する初期化が参考になる。連続的表現混合はhard identity bypassと異なり、「後付け可能」が本研究だけの差分ではない。
- **採用状態：** 表現設計の比較・原理参照。DCAの混合器やQ/K/V変更は未実装。凍結head-onlyの有効性を同論文から保証しない。

### R07. Mixture-of-Depths — Raposo et al.

- **原典・確認：** *Mixture-of-Depths: Dynamically allocating compute in transformer-based language models*、[arXiv:2404.02258v1](https://arxiv.org/abs/2404.02258v1)（2024-04-02）。§§3.3–3.6、**方法節確認**。
- **手法・KV：** 線形routerのscoreで容量内のtokenを選び、選択tokenだけをAttention/MLPへ送る。router重みを勾配経路へ置き、モデルと学習する。系列全体のtop-kが生成時には非因果的になる点を補助予測で扱う。
- **使う点／境界：** 容量を意識したtoken groupingと、学習選択・オンライン選択の区別。選択tokenだけのattentionを本研究の全prefix KV契約と同一視しない。未来tokenを参照するtop-kをdecodeへ持ち込めない。
- **採用状態：** 比較・将来候補。top-k容量routingや共同事前学習は採用していない。

### R08. Dr.LLM — Heakl et al.

- **原典・確認：** *Dr.LLM: Dynamic Layer Routing in LLMs*、[arXiv:2510.12773v2](https://arxiv.org/abs/2510.12773v2)（2026-05-18）、ICLR 2026。§3.1・MCTS教師探索・§6/Table6、**方法節確認**。
- **手法・KV：** 凍結モデルの前層状態を要約する層別MLPがskip/execute/repeatを選ぶ。MCTS経路を教師に学習し、推論routerは**入力系列につき一度**実行する。系列固定経路をKV整合性の理由とする。
- **使う点／境界：** 系列単位baselineと実際の前層状態の価値。Table6の“first layer”は入力embeddingであり、初段Attention＋現在状態の実験ではない。
- **採用状態：** 比較候補。MCTS・repeat・系列固定経路の再現は未実装。凍結routingによる品質改善一般を新規性にしない。

### R09. Dynamic layer selection — Glavas et al.

- **原典・確認：** *Dynamic layer selection in decoder-only transformers*、[arXiv:2410.20022v1](https://arxiv.org/html/2410.20022v1)（2024-10-26）。§3.2・Appendix A.4.3、**方法節確認**。
- **手法・条件：** 線形Gumbel-Softmax controllerでhidden入力と定数入力を比較。主実験はOPT-1.3B共同学習、凍結アブレーションはlayer dropoutで事前調整したOPT-350M。調べた条件ではhiddenの明確な優位が得られにくかった。
- **使う点／境界：** 学習済み定数入力・強い固定maskの対照を置き、情報価値と平均的な層重要度を区別する。線形router一般の不可能性定理でも、未調整の元モデル全般の結果でもない。遅延KV契約は当該節から未確認。
- **採用状態：** 比較設計への反映。新しいheadの有効性は独立評価が必要。

### R10. FiRST — Jain et al.

- **原典・確認：** *FiRST: Finetuning Router-Selective Transformers for Input-Adaptive Latency Reduction*、[Findings EMNLP 2025 PDF](https://aclanthology.org/2025.findings-emnlp.1197.pdf)、DOI [10.18653/v1/2025.findings-emnlp.1197](https://doi.org/10.18653/v1/2025.findings-emnlp.1197)。§§3–4.1・学習手順、**方法節確認**。
- **手法・KV：** pre-layer hiddenへbiasなし線形routerを置き、tokenのsigmoid出力をprompt内で平均する。凍結backboneでrouterを学習後、routerを固定してLoRAを学習する。prefillの経路をdecode全体で固定し、後から別層を再開しない。
- **使う点／境界：** 低overheadのprompt-conditioned対照。最終品質をhead-onlyの結果と読まず、token-wise再開に固定経路のcache説明を適用しない。
- **採用状態：** 比較候補。LoRA・系列固定routingは未実装。

### R11. SkipDecode — Del Corro et al.

- **原典・確認：** *SkipDecode: Autoregressive Skip Decoding with Batching and Caching for Efficient LLM Inference*、[arXiv:2307.02628v1](https://arxiv.org/abs/2307.02628v1)（2023-07-05）。§§2.1–2.3・§3、**方法節確認**。
- **手法・KV：** batch共通の位置別scheduleを使い、後続位置の計算量を単調に減らす。初期warmup層と上層を残し、実験ではOPTをそのscheduleに合わせてfinetuneする。後続tokenが必要とする過去状態は先行tokenですでに計算済みとなる。
- **使う点／境界：** 再開を制限してKV補完を不要にする対照。単調経路の保証は自由なON/OFFへ拡張できず、公開speedupも今回の環境へ転記できない。
- **採用状態：** 比較・将来候補。現行routerの自由な逐次判断を単調scheduleへ制限していない。

## 3. 保存状態・遅延KV・補完の研究

### K01. LazyLLM — Fu et al.

- **原典・確認：** *LazyLLM: Dynamic Token Pruning for Efficient Long Context LLM Inference*、[arXiv:2407.14057v1](https://arxiv.org/abs/2407.14057v1)（2024-07-19）、[Apple公式掲載](https://machinelearning.apple.com/research/dynamic-token-pruning)。§3.2のprogressive pruning・Aux Cache、**方法節確認**。
- **手法・状態：** 学習なしでprefillから文脈tokenをAttention scoreにより間引く。後のdecodeで再選択されたtokenについて、保存hiddenから不足計算を再開する。
- **使う点／境界：** pending hiddenと存在するKVを分け、元位置と再開点を保存する原理。遅延保存・需要時補完は既知。ただし文脈pruning後の近似attentionと、本研究の固定route下の全prefix補完は異なる。
- **採用状態：** hidden/位置の保存と需要時補完を独立実装。token pruningや下流Attention/MLP再実行は採用していない。

### K02. vSkipper — Da, Ferhatosmanoglu, Kalyvianaki

- **原典・確認：** *vSkipper: Translating Dynamic Layer Skipping into LLM Serving Gains*、[arXiv:2609.37062v1](https://arxiv.org/abs/2609.37062v1)（2026-09-29、preprint）。§§3.1–3.4・Algorithm1、**方法節確認**。
- **手法・KV：** SGLangのcaptured graph内でRUN/Project-Onlyの行集合を作り、device上でroute metadataを更新する。各行はOFFでも自分の層のKVを即時生成する。FlexiDepth利用時のskip projectorはadapterである。
- **使う点／境界：** own-layer整合性、古いrow mapの禁止、packing、実測による採算判定。異なるrequestの同時刻cohortと同層の過去pendingを束ねる処理は別。閾値を他機器へ転記しない。dense切替は方策出力を変え得る。
- **採用状態：** KV参照契約と実測費用を採用。SGLang、CUDA Graph、cohort kernel、dense切替は未実装。

### K03. Residual Stream / KV-Direct — Qasim et al.

- **原典・確認：** *The Residual Stream Is All You Need: On the Redundancy of the KV Cache in Transformer Inference*、[arXiv:2603.19664v1](https://arxiv.org/html/2603.19664v1)（2026-03-20、preprint）。§§3.1–3.4・Propositions3.1–3.2・Algorithm1、**方法節確認**。
- **使う点：** 正しい対象層の入力があれば、その層のnorm・射影・位置変換でKVを再構成できる。固定経路で保存した実入力への直接射影はこの原理に対応する。
- **流用不可：** §3.4の単一残差を全層で共有する容量表現を、全層への直接射影だけの実装保証にしない。一般の層入力は異なり、anchorから復元するなら途中blockのreplayが必要。最近KVの予算固定も、入力保存を含む総容量一定を意味しない。
- **採用状態：** per-layer射影を実装。実際のepsilon・Qwen3 K norm・RoPEを含める。論文のoperation-order前提を外してbit一致を主張しない。

### K04. Residual AnchorKV — Li et al.

- **原典・確認：** *AnchorKV: Lossless Key-Value Cache Reconstruction from Layer-Sparse Residual Anchors*、[arXiv:2611.00117v1](https://arxiv.org/html/2611.00117v1)（表示提出日2026-10-28、preprint）。§§4.1–4.4・Algorithms1–2・§5数値条件、**方法節確認**。同名の圧縮・token選別論文とは区別する。
- **手法・状態：** 休止sessionのfull-prefix残差anchorを保持し、再開時に直接射影と途中blockのcascade replayを共有する。**§4.4は需要層と保存予算に対するexact DPを既に示す。**
- **使う点／境界：** GQAを含む容量比較、依存関係と再計算共有、有限最適性の条件。CPU/GPUのbit一致にはprecision・kernel・position・mask・batching/chunkingの一致が要る。cold-session replay費用を今回の同層直接射影費用と同一視しない。
- **採用状態：** 条件付き有限DPと数値境界の参照。anchor配置・全prefix block replayは未実装。

### K05. CAPTURE — Lee et al.

- **原典・確認：** *Throughput-Oriented LLM Inference via KV-Activation Hybrid Caching with a Single GPU*、ICCD 2025、DOI [10.1109/ICCD65941.2025.00045](https://doi.org/10.1109/ICCD65941.2025.00045)。[著者PDF](https://jaehyuk-huh.github.io/papers/lee_iccd2025_capture.pdf)、[arXiv:2501.01792v2](https://arxiv.org/abs/2501.01792v2)（2026-10-11）。§IV・Algorithm1・dynamic minibatch、**方法節確認**。v1は *Efficient LLM Inference with Activation Checkpointing and Hybrid Caching*。
- **手法・状態：** activationとKVの保存を混在させ、CPU/GPU転送とKV再計算をdouble-bufferで重ねる。容量配分とminibatch形成に計算・通信費用を使う。
- **使う点／境界：** 永続状態・一時buffer・転送の分離と全工程のprofiling。activationがKVの半分という前提はGQA一般に成立せず、offload利益もGPU常駐へ直結しない。minibatchのgreedy配置を大域最適証明としない。
- **採用状態：** 費用・容量の分離を採用。offload・double buffering・原著schedulerは未実装。

### K06. KVPR — Jiang et al.

- **原典・確認：** *KVPR: Efficient LLM Inference with I/O-Aware KV Cache Partial Recomputation*、[Findings ACL 2025 PDF](https://aclanthology.org/2025.findings-acl.997.pdf)、DOI [10.18653/v1/2025.findings-acl.997](https://doi.org/10.18653/v1/2025.findings-acl.997)。§§3.1–3.3・式6–11・§4、**方法節確認**。
- **手法・状態：** CPUから一部activationを転送してGPUでKVを再計算し、残りのKV転送を並行させる。profiler・scheduler・runtimeを分ける。
- **使う点／境界：** 層入力からの再計算、hardware profiling、bufferとoverlapの計上。OPT/MHA中心の条件と線形compute-rateモデルを、GPU常駐GQA・小さな射影へそのまま流用しない。
- **採用状態：** 校正・計画・実行の分離を実装。通信との同時最適化は未実装。一定のGEMM速度を仮定せずサイズ別に測定する。

## 4. システム最適化の追加原典

### S01. Roofline — Williams, Waterman, Patterson

- **原典・確認：** *Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures*。[UCB/EECS-2008-134](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html)の§3、**方法節確認**。CACM 2009版 DOI [10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785)。
- **使う点／境界：** FLOPsに加え実際のmemory trafficと持続帯域を考える。大きいrow batchの重み再利用を診断できるが、roofは性能上限であり実時間の等式ではない。launch・allocator・shapeを省略した速度保証には使わない。
- **採用状態：** bottleneckの説明原理。今回のDP費用はroofline予測ではなく実測表。

### S02. FlashAttention — Dao et al.

- **原典・確認：** *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*、NeurIPS 2022、[arXiv:2205.14135v2](https://arxiv.org/abs/2205.14135v2)（2022-06-23）。§§3.1–3.2・Theorems1–2・Appendix C、**方法節確認**。
- **使う点／境界：** tiling・再計算・中間結果の非実体化でIOを減らす考え方。packingと最終copyを含む全工程を測る根拠となる。原著のSRAMモデル上のAttention IO定理はKV線形射影・Python・DynamicCacheの最適性証明ではない。
- **採用状態：** IOを含む校正範囲に反映。FlashAttention backend・kernelコードは今回追加していない。

### S03. PagedAttention / vLLM — Kwon et al.

- **原典・確認：** *Efficient Memory Management for Large Language Model Serving with PagedAttention*、SOSP 2023、DOI [10.1145/3600006.3613165](https://doi.org/10.1145/3600006.3613165)、[arXiv:2309.06180v1](https://arxiv.org/abs/2309.06180v1)（2023-09-12）。§§4.1–4.2、§4.4のparallel sampling・Fig.8、**方法節確認**。
- **使う点／境界：** paged layout、参照数、copy-on-writeによる所有権と寿命管理。欠損KVを作る仕組みではない。paged backendへ替えれば全prefix連結の費用構造が変わり、現行費用表を再使用できない。
- **採用状態：** snapshot共有の寿命を明示する原理参照。paged cacheは将来候補であり、現行はDynamicCache。

### S04. Orca — Yu et al.

- **原典・確認：** *Orca: A Distributed Serving System for Transformer-Based Generative Models*、[OSDI 2022正式PDF](https://www.usenix.org/system/files/osdi22-yu.pdf)、pp.521–538。§3・selective batching・Fig.5、**方法節確認**。
- **使う点／境界：** Attentionの依存を残して互換性のあるtoken-wise処理をbatch化する。異なるrequestのiteration間batchingであり、同一request内の状態依存gateを同時決定できるという結果ではない。別層の重みも共通にはならない。
- **採用状態：** batch可能な演算と逐次依存を分ける原理参照。multi-request schedulerは未実装。

### S05. Sarathi-Serve — Agrawal et al.

- **原典・確認：** *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*、OSDI 2024、[arXiv:2403.02310v2](https://arxiv.org/html/2403.02310v2)（2024-06-12）。§§4.1–4.3・§5.4.1、**方法節確認**。
- **使う点／境界：** latency目的を明示してhardware別にchunk/token budgetを選ぶ。prefill分割は過去KVを読むAttentionを含むが、今回の保留KV射影はそのAttentionを実行しない。原著のrequest間SLOやchunk値を流用しない。
- **採用状態：** chunk費用測定・held-out全体検証に反映。chunked prefill servingは未実装。

### S06. Ansor — Zheng et al.

- **原典・確認：** *Ansor: Generating High-Performance Tensor Programs for Deep Learning*、[OSDI 2020正式PDF](https://files.usenix.org/s3fs-public/cdn/osdi20-zheng.pdf)、[arXiv:2006.06762](https://arxiv.org/abs/2006.06762)。§3・§§5–5.2、**方法節確認**。
- **使う点／境界：** 有限の探索候補を明示し、target hardwareで候補を測り費用推定を更新する。推定scoreは予測であり、未測定kernelや全実機の最適性を証明しない。
- **採用状態：** 数値admissionと費用rankingを分離し、測定済み候補だけを使う。TVM/Ansorそのものや学習cost modelは未導入。

### S07. Checkmate — Jain et al.

- **原典・確認：** *Checkmate: Breaking the Memory Wall with Optimal Tensor Rematerialization*、[MLSys 2020正式PDF](https://proceedings.mlsys.org/paper_files/paper/2020/file/0b816ae8f06f8dd3543dc3d9ef196cab-Paper.pdf)、[arXiv:1910.02653](https://arxiv.org/abs/1910.02653)。本文§§4.1–4.4のgraph/cost、schedule、memory制約、**方法節確認**。
- **使う点／境界：** live tensor・依存・解放時点・profile費用を明示して最適化する。静的な学習DAGと、将来gateで需要が変わるdecodeは同じ問題ではない。
- **採用状態：** 現行DPのscopeをchunk workspaceに限定する説明へ反映。全pendingの保持・再計算・層間共有寿命を同時最適化するschedulerは未実装。

### S08. AsymCache — Shi et al.

- **原典・確認：** *Multi-Segment Attention: Enabling Efficient KV-Cache Management for Faster Large Language Model Serving*、[arXiv:2606.02964v1](https://arxiv.org/abs/2606.02964v1)（2026-06-01）。§§4.1–4.3・§§5.1–5.3、**方法節確認**。直接PDF取得が失敗したためalphaXivの`fullText:true`で原著全文を取得し、生成要約は根拠にしていない。
- **使う点／境界：** hit率より全体latencyを目的にし、segment-aware kernelと再計算費用を見る。§5.1の負荷依存prefill chunk調整はheuristicであり、保存入力のKV射影分割DPではない。
- **採用状態：** 全工程費用の評価原理。multi-segment Attention・KV eviction・prefix再prefillは未実装。

## 5. 要旨・公式概要までの追加候補

これらは**概要のみ**。詳細なKV意味論や最適性を主張する前に、方法節を読む必要がある。

| ID・一次資料 | 確認した概要と適用境界 | 状態 |
|---|---|---|
| L01 — Elhoushi et al., *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding*。[ACL 2024](https://aclanthology.org/2024.acl-long.681/)、DOI [10.18653/v1/2024.acl-long.681](https://doi.org/10.18653/v1/2024.acl-long.681)、[Meta公式概要](https://ai.meta.com/research/publications/layerskip-enabling-early-exit-inference-and-self-speculative-decoding/) | layer dropoutとearly-exit損失でモデルを学習し、残りの層でdraftを検証する。共有計算と検証の発想が参考。未変更の凍結モデルへそのまま適用できるとは確認していない | 比較・将来、未実装 |
| L02 — Sikdar, *LayerRoute: Input-Conditioned Adaptive Layer Skipping via LoRA Fine-Tuning for Agentic Language Models*。[arXiv:2606.01838](https://arxiv.org/abs/2606.01838)（2026-06-01要旨） | 凍結backboneに層別affine/STE routerとAttention LoRAを加える入力別制御。線形・後付け自体の新規性には使えない。KVの詳細は未確認 | 比較候補、未実装 |
| L03 — Filippova et al., *Stochastic KV Routing*。[arXiv:2604.22782](https://arxiv.org/abs/2604.22782)（2026-04要旨） | 自層または先行層のKVを選ぶ学習で層間共有を可能にする。共有するようモデルを適応させる手法であり、未変更checkpointのown-layer正確射影の代用にはならない | 境界確認、未実装 |

## 6. 数値・hardware実装の公式資料

| ID・資料・確認範囲 | 今回へ反映した点 | 流用しない仮定・未実装 |
|---|---|---|
| N01 — [PyTorch 2.8 Numerical accuracy](https://docs.pytorch.org/docs/2.8/notes/numerical_accuracy.html)。“Batched computations or slice computations”“Reduced Precision Reduction for FP16 and BF16 GEMMs”、関連節確認 | 数学的に同じbatch/slice演算でもbit一致は保証されない。dtype・TF32・低精度還元・Torch buildをprofile契約へ記録し、固定routeのKV/logit誤差を別に検査 | 他版・他backendへの自動的な数値同値。greedy token一致だけによる誤差保証 |
| N02 — [NVIDIA Matrix Multiplication Background User's Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)、§§2–3、tile/wave quantization、関連節確認 | サイズによるkernel選択と非滑らかなlatencyを想定し、最大chunk一択や線形費用を仮定しない | vendor例の最良設定をCPUや別shapeへ転記。GPU測定を実施したという扱い |
| N03 — [Triton Matrix Multiplication tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)、cache順序・autotune部分、2026-12-05参照 | packing・stride・tileを含む候補の比較を将来kernel化の設計に使う | tutorialのconfigを万能最適値とすること。今回Triton kernelは未実装 |
| N04 — [Triton autotune API](https://triton-lang.org/main/python-api/generated/triton.autotune.html)、API本文、2026-12-05参照 | 候補測定で同じ書込みが繰り返されるため、live requestのCacheへ繰り返しappendせず測定用出力bufferを使う | 試行ごとの状態をreset/restoreしないまま破壊的処理を計時。今回Triton autotuner自体は未導入 |

現行profileはmodel/revision、層形状、dtype、device、thread、Torch/Transformers、build、backend、layout、RoPE/norm、実行器hashを照合する。量子化のscale/zero-point、独自ABI、fused norm、paged cache、CUDA Graphへ変更した場合は別契約・再校正が必要。[実装](../src/frozen_skip/kv_planner.py)・[17 §5](17_MATHEMATICAL_KV_PLANNER.md)

## 7. OpenAI行列乗算プレプリントとLeanの範囲

**一次資料：** OpenAI, *The matrix multiplication exponent is nine fourths*, 2026-11-24版。[公式README](https://github.com/openai/math/blob/main/preprints/The-matrix-multiplication-exponent-is-nine-fourths-November-24-2026/README.md)、[形式化scopeのMatrix multiplication節](https://github.com/openai/math/blob/main/lean/docs/379.md)。2026-12-05に本文を確認した。

**確認した事実：** 公式公開ページは実在し、著者は形式算術回路モデルで任意の体における正方行列乗算指数が四分の九であると主張する。scopeは平方・長方形指数、除算を許しても平方指数が変わらない結果を形式化したと記載する。一方、**各有限サイズにおける非スカラー乗算／除算ゲート数の具体的下界は未形式化**と明記する。本調査で当該外部Lean repositoryをbuildしたり、主張を独立再現したりしたわけではない。

**本研究への扱い：** 背景参照のみ。漸近的な代数演算数の指数から、有限で長方形のK/V GEMMのCPU/GPU latency、定数係数、memory traffic、丸め誤差は得られない。現行plannerは既存射影kernelを測定して分割を選ぶものであり、このプレプリントの行列乗算アルゴリズムを実装していない。

**本研究自身のLeanとの区別：** [PooledKV.lean](../formal/PooledKV.lean)は、入力列の完全被覆・順序、行ごとの写像の分割保存、宣言容量内の許容性、固定した加法的整数費用表に対する最適性証明書、一様誤差仮定の下での別の加法費用との比較を扱う。Python全入力のrefinement、PyTorch/CUDA、総VRAM、bit一致、実時間最適性、学習方策の品質は形式化していない。定理名・具体証明書・検査手順は[formal README](../formal/README.md)、導出は[17](17_MATHEMATICAL_KV_PLANNER.md)に記す。

## 8. 今回の実装と原典の対応

| 今回の具体的な実装 | 対応する先行原理 | まだ含めない範囲 |
|---|---|---|
| 各層の初段Attention＋実pre-layer入力head、凍結backbone、逐次ON/OFF | R01–R06の制御・表現比較 | これらの原著手法の再現、優位性、新規性確定 |
| 実際のOFF経路入力・元位置の保存、恒等skip区間での入力共有 | K01・K03・K04、S03の所有権の考え方 | 任意層入力を一つの残差で代用、原著anchor replay |
| 同層pendingの分割射影、元位置順の一回append | K02のown-layer契約、S04の演算batch化 | 全層同時の単一GEMM、過去Attention/MLPの一括再実行 |
| 実際の収集済みOFF入力でpacking/norm/KV/K norm/RoPE/output-copyを校正 | K05–K06、S01–S02・S05–S06、N01–N04 | 全route分布の代表性、CPU結果からのGPU保証 |
| 数値admission済みサイズだけの有限DP、workspace制約、証明書checker | K04・S07の条件付き最適化 | 総pending容量・Cache再配置・将来gate需要の共同最適化 |
| profile hashとruntime照合、CLI伝搬、checkpoint/eval設定比較、厳密な参照検査の保持 | N01、再現可能な実験設計 | 設定一致だけによる数値・性能保証 |
| Python証明書からLean命題を生成し、一般定理へ接続する手順 | 有限検査・証明書の形式手法 | timer・低水準kernel・外部OpenAI証明の形式的検証 |

実装先は [router](../src/frozen_skip/qwen3_reference.py)、[planner](../src/frozen_skip/kv_planner.py)、[calibrator](../experiments/qwen3/calibrate_kv.py)、[比較実行](../experiments/qwen3/bench_kv_planner.py)、[CLI](../experiments/qwen3/run.py)、[形式検査](../formal/README.md)。実測結果・合否は[19](19_CALIBRATED_PLANNER_RESULTS.md)へ分離し、本章の文献の存在を本研究の高速化の証拠にしない。今回の変更で論文のコード・重み・図表を同梱していない。

**将来に残るもの：** current-only・constant-input・強い固定maskを含む品質比較、実機時間を使う方策学習、保持メモリを含む跨層scheduler、GPU kernel/CUDA Graph、paged cache、multi-request serving。現行RLOOの報酬は品質代理値と層使用率であり、今回のplanner追加で実時間報酬へ置換したわけではない。

## 9. 新規性について訂正した主張

| 以前の対比・誤読 | 現行の判断 |
|---|---|
| 第1層の一つのheadが全中間層maskを一括予測する | 現行は層別headが共有初段活性＋実pre-layer状態から逐次判断。[01](01_FOUNDATIONS.md)・[11](11_SHARED_ACTIVATION_ROUTING.md) |
| Router-Tuningは系列単位のみ | token/sequence両方。R01 |
| FlexiDepthはlinearやadapterなしを調べていない | 両アブレーションがある。R02 |
| GateSkipには凍結backboneがない | 凍結アブレーションあり。既定学習と実験全体を区別。R04 |
| DCAは後付けできない | pretrained retrofit実験あり。R06 |
| 履歴＋現在の状態を使うroutingが新しい | HeRoが明示的memoryを扱う。固定初段参照の追加価値は個別に検証。R03 |
| 遅延KV、batching、DPの導入が新規性になる | いずれも先行例あり。既知要素の適用と新規性実証を分ける。K01–K06・S04–S07 |
| 残差保存なら常にKVより小さい | attention形状とGQA、共有の実在、寿命に依存。K04–K06 |
| Leanで最適だから必ず速い | 宣言費用モデルの最適性。実時間・数値・品質は別の検証。§7・[17](17_MATHEMATICAL_KV_PLANNER.md) |

## 10. 検索範囲・残る不確実性

**実施方法：** 一次arXiv/ACL/OpenReview/USENIX/MLSys・著者/機関ページ・公式数値文書を優先した。研究論文は直接全文、取得不能ならalphaXivのraw full textで確認した。検索語は以下の系統を使い、タイトル一致で版と原典を再確認した。

| Query family | 主な検索語・追跡先 |
|---|---|
| 動的深さ・後付け制御 | `dynamic layer skipping`, `frozen backbone router`, `linear router`, `token sequence routing` |
| 早期情報・状態依存 | `first layer hidden state`, `history current routing`, `attention difference`, `constant input controller` |
| 欠損KV・再開 | `deferred KV`, `Project-Only`, `residual reconstruction`, `activation cache`, `reactivation` |
| batching・費用最適化 | `projection batching`, `selective batching`, `chunked prefill`, `profiling scheduler`, `rematerialization` |
| 実装前提 | `batched slice numerical accuracy`, `GEMM tile wave quantization`, `autotune reset restore` |

**後方参照：** AnchorKV/KV-DirectからCAPTURE・KVPRへ、routing研究からMoDとearly-exit/cache問題へ辿った。**前方追跡：** FlexiDepthからvSkipperへ、local routerからHeRoへ、系列固定制御のFiRST・Dr.LLMへ拡張した。systems側ではIO、cache所有権、再計算、hardware tuning、有限最適化を別々に照合した。

これは**期限を区切った実用的な調査であり、網羅性・世界初・優先権の証明ではない**。著者の測定は独立追試として数えない。同名AnchorKV、前版CAPTUREの題名、改訂版のアブレーションを区別する。未読の論文を読了件数へ加えない。

未解消の優先候補は、L01–L03の全文、CALM/FREEの同期とcache、PoLarと独立追試、Revolve系checkpointing、今回の初段Attention参照そのものに最も近い追加対照である。旧台帳のREINFORCE/RLOO/CPO/reward-shaping・GQAは背景参照として残すが、今回の25本の方法節調査に含めていない。

## 11. 応用・転用と次の問い

| 分野 | 転用できる考え方 |
|---|---|
| 組合せ最適化・制御 | 観測済みbacklogの有限計画と、未知の将来需要を含む方策問題を分ける |
| 計算機アーキテクチャ | 読書き・packing・copy・shape別kernelを費用へ含め、演算数と実時間を区別する |
| 数値解析・計測科学 | 代数的同値、浮動小数点誤差、経路一致、測定不確かさを独立に検証する |
| 形式手法 | 外部optimizerの有限証明書を検査し、モデルの最適性と実装・実機の保証境界を小さく保つ |

**次に考える問い：** 初段Attention参照を外しても、同じ品質・実時間・パラメータ予算のcurrent-only routerで結果が変わらないなら、提案のどの主張を撤回すべきか。

## ERROR CHECK

- 原著方法節25本、概要のみ3本、公式文書を分離し、重複論文を統合した。
- eager own-layer、他層KVコピー、文脈pruning、anchor全block replay、保存済み同層入力の直接射影を区別した。
- 将来ON位置の予知を、現在backlogの分割最適化に必要な前提として導入していない。
- 実装済みの原理適用、原著手法の未再現、性能・品質・新規性の未検証を分けた。
- OpenAI公式sourceの存在と著者主張、有限gate下界の未形式化、本研究のLean検査範囲を混同していない。
- 本章は数式を再定義せず、完全な変数表・導出・単位検査・反証条件を[17](17_MATHEMATICAL_KV_PLANNER.md)へ接続した。

## 50字超要約

既知のrouter・KV再構成・実測schedulerを原典ごとに照合し、現行の層別逐次判断を維持したまま、観測済み保留KVの分割を有限最適化へ接続した。形式的な最適性は費用モデル内に限り、情報価値・実時間・品質・新規性は独立した実験で判断する。
