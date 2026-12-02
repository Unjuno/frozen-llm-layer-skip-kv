# 02｜各層の線形予測器を生成報酬で学習する

> **現行仕様：逐次条件付き方策。** 各中間層の判断は、その時点の実状態に条件付く。初段活性だけに条件付いた独立な全層マスクではない。実装はRLOOを用いるが、有効性・低分散・収束の速さは未実証。

## 1. 入力・選択・更新

各Decodeトークンで第1Attentionの活性を一度取得し、第1BlockのMLPまで完了する。各中間Blockの直前で、共有活性とそのBlockの実入力を対応する線形予測器へ渡す。1ビットを選択して実行／Skipした後、次のBlockの状態を読む。[入力の正確な定義](11_SHARED_ACTIVATION_ROUTING.md)。

同じプロンプトから、更新前の同じパラメータを用いて複数の生成軌跡を独立に作る。全軌跡の品質と費用代理値を評価し、実際に選択した判断の対数確率から予測器群のみを更新する。Backboneへは勾配を通さない。グループ内のRollout途中ではパラメータを変更しない。

## 2. 変数表

| 記号 | 意味・定義 | SI単位 | 範囲・前提 | 型 |
|---|---|---|---|---|
| \(L,d\) | Block数、Hidden幅 | 1 | \(L\ge3,d\ge1\) | 整数スカラー |
| \(t,j\) | Decode位置、中間層番号 | 1 | \(t\ge0,\ 2\le j\le L-1\) | 整数スカラー |
| \(x\) | 固定した入力プロンプト | 1 | 有限のトークン列 | 離散系列 |
| \(f_t,h_{t,j}\) | 初段共有活性、対象層直前の実状態 | 1 | [11](11_SHARED_ACTIVATION_ROUTING.md)の定義 | 実ベクトル、各長さ \(d\) |
| \(\theta\) | 全中間層の線形予測器の重みとbias | 1 | Backboneを含まない | パラメータ組 |
| \(z_{t,j},p_{t,j}\) | 線形logit、sigmoid後のON確率 | 1 | 実数、\(0<p_{t,j}<1\) | スカラー、確率 |
| \(\varepsilon\) | 探索のためのビット反転率 | 1 | \(0\le\varepsilon<1/2\) | スカラー確率 |
| \(q_{t,j}\) | 探索補正後、実際にサンプルするON確率 | 1 | \(0<q_{t,j}<1\) | スカラー確率 |
| \(m_{t,j},m_t\) | 層の実行ビット、当該トークンのビット列 | 1 | 0=Skip、1=ON | 二値スカラー、長さ \(L-2\) のベクトル |
| \(\mathcal H_t\) | 現在トークンの判断開始までの履歴 | 1 | 生成トークン、過去マスク、KVを含む | 状態の組 |
| \(\pi_\theta\) | 現在トークンのマスク列の条件付き分布 | 1 | 全マスクに関する確率和1 | 確率分布 |
| \(\tau,y_t\) | 全生成軌跡、生成した次トークン | 1 | 最大生成長を固定した離散軌跡 | 系列、整数 |
| \(P_\theta,P_{\rm LLM}\) | 軌跡分布、凍結モデルのトークン選択分布 | 1 | 固定軌跡下で後者は \(\theta\) 非依存 | 確率分布 |
| \(Q(\tau),C(\tau)\) | 品質代理値、中間層の平均ON率 | 1 | いずれも0〜1 | スカラー |
| \(\lambda,R(\tau),J(\theta)\) | 費用係数、軌跡報酬、期待報酬 | 1 | \(\lambda\ge0\)、報酬は有限 | スカラー |
| \(K,i,k\) | 同一プロンプトのRollout数、対象と他軌跡の番号 | 1 | \(K\ge2,\ 1\le i,k\le K\) | 整数スカラー |
| \(R_i,b_i\) | 第 \(i\) 軌跡の報酬、他軌跡の平均報酬 | 1 | 同じ固定方策から独立に生成 | スカラー |
| \(S_\theta(\tau)\) | \(\nabla_\theta\log P_\theta(\tau\mid x)\) | 1 | 微分可能な方策 | パラメータと同形のベクトル |

数学上の微分は実数演算を想定する。実装の浮動小数点丸め、確率の飽和、有限標本による誤差は別に検査する。

## 3. 層ごとの条件付き確率

[11](11_SHARED_ACTIVATION_ROUTING.md)の線形logitから得た確率に探索を適用する。

```math
q_{t,j}=\varepsilon+(1-2\varepsilon)p_{t,j},\qquad
m_{t,j}\sim\operatorname{Bernoulli}(q_{t,j}).
```

前段のビットを選択してから次の実状態が定まるため、確率の連鎖則は次の形になる。

```math
\pi_\theta(m_t\mid\mathcal H_t)
=\prod_{j=2}^{L-1}\Pr_\theta(m_{t,j}\mid\mathcal H_t,m_{t,2:j-1})
=\prod_{j=2}^{L-1}q_{t,j}^{m_{t,j}}(1-q_{t,j})^{1-m_{t,j}}.
```

積に書けても、各確率の入力状態は前段の選択に依存する。**初段活性だけを与えたときに全ビットが独立、という式ではない。** 対数確率は探索後の実際の確率から計算する。探索前の確率を代入すると、サンプリングした方策の勾配にならない。

## 4. 報酬とRLOOの根拠

現行Pilotの品質代理値は完全一致を0.8、文字列類似度を0.2で重み付けする。費用代理値は平均ON率であり、GPU秒数ではない。

```math
R(\tau)=Q(\tau)-\lambda C(\tau),\qquad
J(\theta)=\mathbb E_{\tau\sim P_\theta(\cdot\mid x)}[R(\tau)].
```

最大生成長と語彙を有限に固定し、報酬が有限で、方策が微分可能かつ対象軌跡に正の確率を与えるとする。固定した離散軌跡では、各Hidden StateとKVは凍結モデルおよび既に選択したビット・トークンから定まり、予測器パラメータへの直接の微分経路を持たない。実装のトークン選択はgreedyであり、ここでは決定的な分布として含められる。以下の積・和は、その軌跡で実際に動的判断が発生したDecode位置にわたる。

```math
P_\theta(\tau\mid x)
=\prod_t\pi_\theta(m_t\mid\mathcal H_t)\,
P_{\rm LLM}(y_t\mid x,y_{<t},m_{\le t}).
```

有限和なので微分を和の内部へ移せる。正の確率に対する対数微分の恒等式を使うと、

```math
\nabla_\theta J
=\sum_\tau R(\tau)\nabla_\theta P_\theta(\tau\mid x)
=\sum_\tau P_\theta(\tau\mid x)R(\tau)\nabla_\theta\log P_\theta(\tau\mid x)
=\mathbb E[R(\tau)S_\theta(\tau)].
```

凍結モデルの直接微分はゼロなので、scoreは実際の全判断の和になる。

```math
S_\theta(\tau)
=\sum_t\sum_{j=2}^{L-1}\nabla_\theta
\left[m_{t,j}\log q_{t,j}+(1-m_{t,j})\log(1-q_{t,j})\right].
```

他Rolloutの平均を基準値とする。

```math
b_i=\frac{1}{K-1}\sum_{k\ne i}R_k.
```

同じ固定パラメータで独立に生成すれば、固定したプロンプトとパラメータの下で基準値は対象軌跡から独立である。確率の総和が1であることから、

```math
\mathbb E[S_\theta(\tau)]
=\sum_\tau\nabla_\theta P_\theta(\tau\mid x)
=\nabla_\theta 1=0,\qquad
\mathbb E[b_iS_\theta(\tau_i)]
=\mathbb E[b_i]\mathbb E[S_\theta(\tau_i)]=0.
```

従って、通常のRLOO推定量はこの条件下で期待報酬の勾配に一致する。

```math
\mathbb E\!\left[\frac1K\sum_{i=1}^K(R_i-b_i)S_\theta(\tau_i)\right]
=\nabla_\theta J.
```

**単位確認：** ON率、確率、品質代理値、報酬はすべて無次元。対数の入力も無次元であり、報酬とscoreの積はパラメータに関する勾配の形状を持つ。GPU時間を測定したことにはならない。

**ERROR CHECK：** この導出は不偏性の条件を示すもので、分散低下や収束速度を保証しない。実装の「全Rolloutの品質信号がないグループを更新対象から除く」品質ゲートは選別によるバイアスを生じ得るため、この不偏性の主張に含めない。基準値と報酬は微分対象から切り離す。

## 5. 実装上の必須条件

- 共有活性と対象層の実入力をdetachし、各予測器のlog probabilityだけに勾配を残す。
- 凍結Forwardが `torch.no_grad()` 内でも、予測器の演算と層ごとのlog probabilityの集約は `torch.enable_grad()` 内で行う。
- 先行判断を反映した同じ経路で生成し、後から別のマスクで状態を作り直して学習しない。
- 第1層と最終層の強制ONを、学習したBernoulliの行動として数えない。
- 1グループの生成が完了してから最適化し、勾配が有限、予測器のパラメータ差が非ゼロ、Backboneが不変であることを確認する。
- 学習信号がなく有効更新がゼロなら、成功checkpointとして扱わず後続評価を止める。

合成 `smoke-train` は人工的なON率報酬でこの更新経路を検査する。事前学習済みモデルの問題正解率を改善する実験ではない。実データの実行コマンド・checkpointの互換性・記録項目は[13](13_EXPERIMENT_RUNBOOK.md)を参照。

基礎原理の出典：[Williams (1992), REINFORCE, DOI:10.1007/BF00992696](https://doi.org/10.1007/BF00992696)。本書の逐次状態条件付けは現行実装に合わせた定式化であり、新規性の結論ではない。

[01 骨格](01_FOUNDATIONS.md)｜[11 入力と順序](11_SHARED_ACTIVATION_ROUTING.md)｜[04 評価](04_EVALUATION.md)
