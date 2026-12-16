这段内容讲的是**大语言模型（LLM）在强化学习训练中，如何利用旧模型生成的数据，来更新当前模型**，以及 PPO、GRPO、GSPO 等算法为什么要引入重要性采样和裁剪机制。

这一节其实有一条非常清晰的逻辑主线：

```
模型生成回答的成本很高
        ↓
希望生成一批回答，进行多次参数更新
        ↓
更新后模型发生变化，产生异策略问题
        ↓
直接使用旧数据会导致梯度估计有偏
        ↓
引入重要性采样（Importance Sampling）
        ↓
序列级重要性采样的方差太大
        ↓
改用词元级重要性采样（Token-level IS）
        ↓
引入偏差，且模型可能偏离旧策略太远
        ↓
引入 PPO / GRPO 裁剪机制
        ↓
探索其他解决方案，如 CISPO、GSPO
```

建议你带着下面三个问题阅读整节内容：

1. 为什么使用旧模型生成的数据会导致梯度有偏？
2. 为什么重要性采样可以消除偏差，却又会引入高方差？
3. PPO、GRPO、GSPO 分别是如何在偏差和方差之间进行权衡的？

下面按照原文的顺序，从直觉、数学推导和代码实现三个方面详细解释。

------

# 一、LLM 中的同策略与异策略强化学习

## 1.1 先回顾 LLM 强化学习是怎么训练的

假设我们正在训练一个数学推理模型。

给模型一个问题：

> 已知 \(2x+3=7\)，求 \(x\)。

模型生成了四条回答：

| 回答    | 内容                    | Reward |
| ------- | ----------------------- | ------ |
| \(y_1\) | \(2x=4\)，所以 \(x=2\)  | 1      |
| \(y_2\) | \(2x=10\)，所以 \(x=5\) | 0      |
| \(y_3\) | \(x=(7-3)/2=2\)         | 1      |
| \(y_4\) | \(x=7-3=4\)             | 0      |

强化学习希望通过这些奖励来调整模型参数，使模型：

- 以后更容易生成正确回答。
- 以后更少生成错误回答。

在 LLM 中，我们可以将强化学习的概念对应起来。

| 强化学习概念    | LLM 中的含义                  |
| --------------- | ----------------------------- |
| State 状态      | Prompt 和已经生成的 Token     |
| Action 动作     | 下一个生成的 Token            |
| Policy 策略     | 语言模型给出的 Token 概率分布 |
| Trajectory 轨迹 | 完整的回答                    |
| Reward 奖励     | 回答的正确性或质量评分        |
| Episode 回合    | 一次完整的回答生成过程        |

例如，模型生成：

```
Prompt：2 + 3 等于多少？

Token 1：答案
Token 2：是
Token 3：5
Token 4：。
```

每生成一个 Token，就相当于智能体做了一次动作选择。

因此，一条完整回答本质上是一系列连续决策。

------

## 1.2 同策略训练（On-Policy）

假设当前模型参数为 \(\theta_0\)。

我们首先使用这个模型生成 1024 条回答，然后使用这 1024 条回答进行一次梯度更新。

```
模型 θ₀
   │
   ├── 生成 1024 条回答
   │
   ├── 计算奖励
   │
   └── 一次梯度更新
           ↓
        模型 θ₁
           │
           ├── 重新生成 1024 条回答
           │
           ├── 计算奖励
           │
           └── 一次梯度更新
                   ↓
                模型 θ₂
```

每次进行梯度更新时，训练数据都是由更新前的当前模型生成的。

因此：

\[ \pi_{\mathrm{behavior}}=\pi_{\mathrm{current}} \]

这就是原文中的同策略设置。

### 有什么问题？

LLM 的生成过程可能非常耗时，尤其是长推理任务。

假设一次训练中：

- 生成 1024 条回答需要 100 秒。
- 完成一次梯度更新需要 10 秒。

那么仅仅更新一次模型，就需要 110 秒。

如果每更新一次都要重新生成回答，大量计算资源都会消耗在推理阶段。

很自然地，我们会想到：

**能不能生成一次数据，然后连续训练多次？**

这就是本节研究异策略强化学习的动机。

------

## 1.3 异策略训练（Off-Policy）

现在同样生成 1024 条回答，但将它们拆成四个 Mini-batch，每个包含 256 条回答。

```
                   模型 θ₀
                      │
                生成 1024 条回答
                      │
              ┌───────┴───────┐
              │    旧数据集    │
              └───────┬───────┘
                      │
Mini-batch 1：256 条 ──→ θ₀ → θ₁
                      │
Mini-batch 2：256 条 ──→ θ₁ → θ₂
                      │
Mini-batch 3：256 条 ──→ θ₂ → θ₃
                      │
Mini-batch 4：256 条 ──→ θ₃ → θ₄
```

注意这里发生了什么。

| 更新次数 | 数据生成模型 | 当前训练模型 | 策略关系   |
| -------- | ------------ | ------------ | ---------- |
| 第一次   | \(\theta_0\) | \(\theta_0\) | On-Policy  |
| 第二次   | \(\theta_0\) | \(\theta_1\) | Off-Policy |
| 第三次   | \(\theta_0\) | \(\theta_2\) | Off-Policy |
| 第四次   | \(\theta_0\) | \(\theta_3\) | Off-Policy |

从第二次更新开始，生成数据的模型和正在被训练的模型就不同了。

这就是原文所说的异策略问题。

这里有一个很重要的细节：

**即使每条回答只使用一次，也可能产生异策略问题。**

因为虽然第二个 Mini-batch 中的数据此前没有参与过训练，但它仍然是由旧模型 \(\theta_0\) 生成的，而当前模型已经变成了 \(\theta_1\)。

如果进一步对整个数据集训练多个 Epoch，那么数据还会被重复使用，策略差异可能进一步增大。

------

# 二、6.1 重要性重加权（Importance Reweighting）

## 2.1 首先理解策略梯度

在解释公式（44）之前，我们需要回顾策略梯度。

我们的训练目标是最大化模型生成回答的期望奖励：

\[ J(\theta)= \mathbb E_{x\sim\rho} \mathbb E_{y\sim\pi_\theta(y|x)} [r(y|x)] \]

其中：

| 符号                    | 含义                          |
| ----------------------- | ----------------------------- |
| \(x\)                   | 输入问题 Prompt               |
| \(\rho\)                | 问题的分布                    |
| \(y\)                   | 模型生成的完整回答            |
| \(\theta\)              | 当前模型参数                  |
| \(\pi_\theta(y\mid x)\) | 当前模型生成回答 \(y\) 的概率 |
| \(r(y\mid x)\)          | 回答获得的奖励                |
| \(\pi_0\)               | 生成训练数据时使用的旧模型    |

为了简化推导，下面暂时固定一个问题 \(x\)，省略对 \(x\) 的期望。

那么目标函数就是：

\[ J(\theta)=\sum_y\pi_\theta(y|x)r(y|x) \]

对参数求导，假设奖励函数本身不依赖于 \(\theta\)：

\[ \nabla_\theta J(\theta) = \sum_y r(y|x)\nabla_\theta\pi_\theta(y|x) \]

利用对数导数技巧：

\[ \nabla_\theta\log p_\theta = \frac{\nabla_\theta p_\theta}{p_\theta} \]

得到：

\[ \nabla_\theta p_\theta = p_\theta\nabla_\theta\log p_\theta \]

代入上式：

\[ \nabla_\theta J(\theta) = \sum_y \pi_\theta(y|x)r(y|x) \nabla_\theta\log\pi_\theta(y|x) \]

重新写成期望形式：

\[ \boxed{ \nabla_\theta J(\theta) = \mathbb E_{y\sim\pi_\theta} \left[ r(y|x)\nabla_\theta\log\pi_\theta(y|x) \right] } \]

这就是基本的 REINFORCE 策略梯度公式。

直观上可以理解为：

\[ \underbrace{r(y|x)}_{\text{这个回答有多好}} \times \underbrace{\nabla_\theta\log\pi_\theta(y|x)}_{\text{如何提高这个回答的概率}} \]

在梯度上升中，正奖励会推动模型提高该回答的概率，负奖励会推动模型降低该回答的概率。

------

## 2.2 公式（44）：为什么直接使用旧数据会有偏差？

原文的公式（44）为：

\[ \begin{aligned} &\mathbb E_{x\sim\rho} \mathbb E_{y\sim\pi_0} [r(y|x)\nabla_\theta\log\pi_\theta(y|x)]\\ &\neq \mathbb E_{x\sim\rho} \mathbb E_{y\sim\pi_\theta} [r(y|x)\nabla_\theta\log\pi_\theta(y|x)] \end{aligned} \]

观察一下左右两边。

除了采样分布不同，其他部分完全相同。

左边：

\[ \mathbb E_{\color{red}{y\sim\pi_0}}[\cdots] \]

右边：

\[ \mathbb E_{\color{green}{y\sim\pi_\theta}}[\cdots] \]

我们真正想计算的是右边，但是手中拥有的样本来自左边。

### 举一个非常简单的例子

假设模型只有三种可能的回答。

| 回答 | 旧模型概率 \(\pi_0\) | 当前模型概率 \(\pi_\theta\) | 奖励 |
| ---- | -------------------- | --------------------------- | ---- |
| A    | 60%                  | 20%                         | 0    |
| B    | 30%                  | 30%                         | 1    |
| C    | 10%                  | 50%                         | 2    |

经过几次训练，当前模型已经学会了更多地生成高奖励回答 C。

如果使用当前模型采样，期望奖励为：

\[ \mathbb E_{\pi_\theta}[r] =0.2\times0+0.3\times1+0.5\times2 =\boxed{1.3} \]

但如果使用旧模型采样，期望奖励为：

\[ \mathbb E_{\pi_0}[r] =0.6\times0+0.3\times1+0.1\times2 =\boxed{0.5} \]

两者差异很大。

原因在于，旧模型产生的数据中：

- 回答 A 出现得太多。
- 回答 C 出现得太少。
- 回答 B 的比例恰好合适。

即使我们重新使用当前模型计算每条旧回答的 Log Probability，也无法改变这些回答在数据集中出现的频率。

这里为了直观，使用的是期望奖励。将奖励换成整个梯度项，道理完全相同。

\[ f_\theta(y)=r(y|x)\nabla_\theta\log\pi_\theta(y|x) \]

一般情况下：

\[ \mathbb E_{\pi_0}[f_\theta(y)] \neq \mathbb E_{\pi_\theta}[f_\theta(y)] \]

这就是朴素异策略梯度估计量的偏差来源。

而且，即使使用无限多的旧模型样本，这种偏差也不会自动消失。

------

## 2.3 公式（45）：重要性采样如何解决这个问题？

既然旧模型生成的回答比例不正确，我们能不能人为调整每条回答的权重？

答案是可以。

定义重要性权重：

\[ \boxed{ w(y)=\frac{\pi_\theta(y|x)}{\pi_0(y|x)} } \]

注意分子和分母的顺序：

\[ \text{重要性权重} = \frac{\text{希望得到的分布}}{\text{实际采样的分布}} \]

继续使用刚才的例子。

| 回答 | 旧概率 | 当前概率 | 权重 \(w\) |
| ---- | ------ | -------- | ---------- |
| A    | 0.6    | 0.2      | \(1/3\)    |
| B    | 0.3    | 0.3      | \(1\)      |
| C    | 0.1    | 0.5      | \(5\)      |

假设旧模型生成了 100 条回答，恰好符合其概率比例。

| 回答 | 实际样本数量 | 权重    | 加权后的等效数量 |
| ---- | ------------ | ------- | ---------------- |
| A    | 60           | \(1/3\) | 20               |
| B    | 30           | 1       | 30               |
| C    | 10           | 5       | 50               |

经过加权之后，就恢复了当前模型应该具有的样本比例。

重新计算期望奖励：

\[ \begin{aligned} \mathbb E_{\pi_0}[wr] &=0.6\times\frac13\times0\\ &\quad+0.3\times1\times1\\ &\quad+0.1\times5\times2\\ &=\boxed{1.3} \end{aligned} \]

与当前策略的期望奖励完全相同。

这就是重要性采样的核心思想。

**我们无法改变过去已经采集到的数据，但可以改变这些数据在当前计算中的贡献。**

因此，原来的朴素异策略梯度：

\[ \mathbb E_{y\sim\pi_0} [r(y|x)\nabla_\theta\log\pi_\theta(y|x)] \]

可以修改成公式（45）：

\[ \boxed{ \mathbb E_{y\sim\pi_0} \left[ \underbrace{ \frac{\pi_\theta(y|x)}{\pi_0(y|x)} }_{\text{重要性权重}} r(y|x) \nabla_\theta\log\pi_\theta(y|x) \right] } \]

------

## 2.4 公式（46）：为什么重要性采样是无偏的？

数学证明非常简单。

令：

\[ f_\theta(y)=r(y|x)\nabla_\theta\log\pi_\theta(y|x) \]

则：

\[ \begin{aligned} &\mathbb E_{y\sim\pi_0} \left[ \frac{\pi_\theta(y|x)}{\pi_0(y|x)} f_\theta(y) \right]\\ &=\sum_y \pi_0(y|x) \frac{\pi_\theta(y|x)}{\pi_0(y|x)} f_\theta(y)\\ &=\sum_y\pi_\theta(y|x)f_\theta(y)\\ &=\mathbb E_{y\sim\pi_\theta}[f_\theta(y)] \end{aligned} \]

旧策略的概率恰好被约掉。

因此：

\[ \boxed{ \mathbb E_{\pi_0} \left[\frac{\pi_\theta}{\pi_0}f_\theta\right] = \mathbb E_{\pi_\theta}[f_\theta] } \]

这就是公式（46）。

当然，这要求满足覆盖条件：

\[ \pi_\theta(y|x)>0 \Rightarrow \pi_0(y|x)>0 \]

否则，某条回答在旧模型中根本不可能被采集到，我们也就无法通过重加权恢复它的贡献。

------

# 三、为什么不能直接对 LLM 使用序列级重要性采样？

既然重要性采样能够得到无偏估计量，为什么后面还要发明这么多方法？

原因在于：

**无偏并不代表估计结果稳定。**

## 3.1 先理解偏差与方差

假设我们希望估计一个真实值 100。

下面是三种估计方法每次得到的结果。

| 实验次数 | 方法 A | 方法 B | 方法 C |
| -------- | ------ | ------ | ------ |
| 1        | 79     | 10     | 96     |
| 2        | 81     | 190    | 98     |
| 3        | 80     | 20     | 100    |
| 4        | 82     | 180    | 102    |
| 5        | 78     | 100    | 104    |
| 平均值   | 80     | 100    | 100    |

- 方法 A 具有较高偏差，但波动很小。
- 方法 B 平均值正确，但方差很大。
- 方法 C 同时具有较低的偏差和方差。

偏差衡量估计量的期望与真实值之间的差距：

\[ \operatorname{Bias}(\hat g) = \mathbb E[\hat g]-g \]

方差衡量估计结果的波动程度：

\[ \operatorname{Var}(\hat g) = \mathbb E[(\hat g-\mathbb E[\hat g])^2] \]

对于标量估计量，有：

\[ \operatorname{MSE}(\hat g) = \operatorname{Bias}(\hat g)^2 + \operatorname{Var}(\hat g) \]

在深度强化学习中，每次只能使用有限数量的样本来估计梯度。

如果梯度方差非常大，模型可能在不同训练步骤中得到大小悬殊、方向差异很大的更新，导致训练不稳定。

因此，有时候我们愿意接受一定的偏差，以换取更稳定的梯度。

这就是 **Bias-Variance Tradeoff（偏差与方差的权衡）**。

------

## 3.2 重要性采样为什么会增大方差？

假设某个回答：

\[ \pi_0(y|x)=0.0001 \]

而当前模型生成它的概率为：

\[ \pi_\theta(y|x)=0.1 \]

那么重要性权重为：

\[ w=\frac{0.1}{0.0001}=1000 \]

意味着这个样本一旦出现，就会产生非常大的贡献。

但由于它在旧模型下出现的概率极低，可能发生：

- 大多数 Batch 根本没有这个样本。
- 偶尔某个 Batch 出现了这个样本。
- 该 Batch 的梯度突然变得非常大。

从长期平均来看，估计结果可以是正确的。

但从单次训练来看，模型参数可能经历非常剧烈的波动。

原文中提到权重最大为 \(C\) 时，方差可能有 \(C\) 量级的放大，可以从二阶矩来理解。

若 \(0\leq w\leq C\)，那么：

\[ w^2\leq Cw \]

因此：

\[ \begin{aligned} \mathbb E_{\pi_0}[w^2f^2] &\leq C\mathbb E_{\pi_0}[wf^2]\\ &=C\mathbb E_{\pi_\theta}[f^2] \end{aligned} \]

说明非常大的重要性权重能够显著放大估计量的二阶矩。实际方差放大多少还取决于具体分布及被估计的函数。

------

## 3.3 公式（47）：为什么 LLM 中的问题更加严重？

LLM 是自回归模型（Autoregressive Model）。

一条回答表示为：

\[ y=(y_1,y_2,\ldots,y_L) \]

根据概率的链式法则：

\[ \pi_\theta(y|x) = \prod_{t=1}^{L} \pi_\theta(y_t|x,y_{<t}) \]

展开就是：

\[ \begin{aligned} \pi_\theta(y|x) =&\pi_\theta(y_1|x)\\ &\times\pi_\theta(y_2|x,y_1)\\ &\times\pi_\theta(y_3|x,y_1,y_2)\\ &\times\cdots \end{aligned} \]

因此，整条回答的重要性权重为：

\[ \boxed{ \frac{\pi_\theta(y|x)}{\pi_0(y|x)} = \prod_{t=1}^{L} \frac{\pi_\theta(y_t|x,y_{<t})} {\pi_0(y_t|x,y_{<t})} } \]

这就是公式（47）。

为了方便后面讨论，我们定义：

\[ w_t= \frac{\pi_\theta(y_t|x,y_{<t})} {\pi_0(y_t|x,y_{<t})} \]

那么序列级重要性权重就是：

\[ W=\prod_{t=1}^{L}w_t \]

### 这里隐藏着一个非常严重的问题

假设当前模型对这条回答中的每个 Token，给出的概率都只比旧模型高 1%。

也就是：

\[ w_t=1.01 \]

那么：

\[ W=1.01^L \]

| 回答长度 \(L\) | 序列级重要性权重      |
| -------------- | --------------------- |
| 1              | 1.01                  |
| 10             | 1.10                  |
| 100            | 2.70                  |
| 500            | 144.77                |
| 1000           | 20959.16              |
| 2000           | \(4.39\times10^8\)    |
| 4096           | \(5.01\times10^{17}\) |

反过来，如果每个 Token 的概率都降低 1%：

\[ W=0.99^L \]

当 \(L=1000\) 时：

\[ W\approx0.000043 \]

每个 Token 上非常微小的概率变化，经过长序列的连乘之后，可能变成极大的差异。

实际训练中，各个 Token 的概率比有大有小，部分变化会相互抵消，但这种乘法结构仍然可能带来严重的方差问题。

尤其对于数学推理模型，一条回答可能包含几千甚至几万个 Token。

这就是为什么直接使用完整序列的重要性采样非常困难。

------

# 四、6.2.1 词元级重要性重加权

这是整节内容最核心的部分之一。

既然所有 Token 的重要性权重连乘会导致方差过大，那么能否让每个 Token 只使用自己的权重？

这就是 PPO、GRPO 使用的词元级重要性重加权方法。

## 4.1 首先展开序列级策略梯度

前面已经知道：

\[ \pi_\theta(y|x) = \prod_{t=1}^{L} \pi_\theta(y_t|x,y_{<t}) \]

两边取对数：

\[ \log\pi_\theta(y|x) = \sum_{t=1}^{L} \log\pi_\theta(y_t|x,y_{<t}) \]

再求导：

\[ \nabla_\theta\log\pi_\theta(y|x) = \sum_{t=1}^{L} \nabla_\theta\log\pi_\theta(y_t|x,y_{<t}) \]

为了简化书写，定义：

\[ g_t=\nabla_\theta\log\pi_\theta(y_t|x,y_{<t}) \]

那么完整回答的对数概率梯度为：

\[ \nabla_\theta\log\pi_\theta(y|x)=\sum_{t=1}^{L}g_t \]

完整回答的重要性权重则为：

\[ W=\prod_{t=1}^{L}w_t \]

注意这里的区别：

- 概率的关系是连乘。
- 对数概率的关系是求和。
- 对数概率梯度的关系也是求和。

------

## 4.2 公式（49）：序列级重要性重加权

省略外层期望，一条回答对应的梯度估计量为：

\[ \boxed{ \hat g_{\mathrm{sequence}} = r \left(\prod_{t=1}^{L}w_t\right) \left(\sum_{t=1}^{L}g_t\right) } \]

假设一条回答只有三个 Token，那么：

\[ \hat g_{\mathrm{sequence}} = r(w_1w_2w_3)(g_1+g_2+g_3) \]

展开：

\[ \begin{aligned} \hat g_{\mathrm{sequence}} =&r(w_1w_2w_3)g_1\\ &+r(w_1w_2w_3)g_2\\ &+r(w_1w_2w_3)g_3 \end{aligned} \]

每一个 Token 的梯度，都乘上了完整序列的重要性权重。

```
Token 1       Token 2       Token 3
   │             │             │
  g₁            g₂            g₃
   │             │             │
   ×             ×             ×
 w₁w₂w₃        w₁w₂w₃        w₁w₂w₃
```

只要某个位置的权重特别大，就可能影响整条回答的所有 Token。

------

## 4.3 公式（48）：词元级重要性重加权

现在改成每个 Token 只乘自己的权重：

\[ \boxed{ \hat g_{\mathrm{token}} = r\sum_{t=1}^{L}w_tg_t } \]

对于三个 Token：

\[ \hat g_{\mathrm{token}} = r(w_1g_1+w_2g_2+w_3g_3) \]

```
Token 1       Token 2       Token 3
   │             │             │
  g₁            g₂            g₃
   │             │             │
   ×             ×             ×
  w₁            w₂            w₃
```

这样就消除了长序列重要性权重连乘带来的指数放大问题。

### 数值对比

假设：

\[ w_1=1.5,\quad w_2=2,\quad w_3=3 \]

那么：

\[ W=1.5\times2\times3=9 \]

两种方法分别得到：

\[ \hat g_{\mathrm{sequence}} =r(9g_1+9g_2+9g_3) \]\[ \hat g_{\mathrm{token}} =r(1.5g_1+2g_2+3g_3) \]

| Token   | 序列级权重 | 词元级权重 |
| ------- | ---------- | ---------- |
| Token 1 | 9          | 1.5        |
| Token 2 | 9          | 2          |
| Token 3 | 9          | 3          |

词元级重加权通常能够显著降低方差。

但这里也出现了一个新的问题：

\[ r\left(\prod_tw_t\right)\sum_tg_t \neq r\sum_tw_tg_t \]

我们修改了公式。

因此，原本的无偏性一般也就不再成立。

那么修改后的估计量究竟在优化什么？

这就引出了接下来非常重要的代理目标（Surrogate Objective）。

------

# 五、公式（50）—（54）：如何理解代理目标？

## 5.1 什么是代理目标？

我们的真正目标是：

\[ J(\theta) = \mathbb E_{y\sim\pi_\theta}[r(y|x)] \]

也就是让当前模型从头到尾生成一条回答，评估它的期望奖励。

但为了得到更加稳定、容易计算的梯度，我们构造一个近似目标：

\[ J^{\mathrm{surrogate}}(\theta) \]

希望优化这个目标，也能够在一定程度上提高真实目标。

这就是代理目标。

理解代理目标的意义在于，它能够告诉我们：

**当我们使用一个有偏的梯度估计量时，实际上在优化一个什么样的问题。**

------

## 5.2 公式（50）：构造一个混合策略

假设一条回答包括 5 个 Token。

旧策略为 \(\pi_0\)，当前策略为 \(\pi_\theta\)。

正常情况下，旧模型生成回答：

| Token 1 | Token 2 | Token 3 | Token 4 | Token 5 |
| ------- | ------- | ------- | ------- | ------- |
| 旧      | 旧      | 旧      | 旧      | 旧      |

我们真正希望优化的当前模型：

| Token 1 | Token 2 | Token 3 | Token 4 | Token 5 |
| ------- | ------- | ------- | ------- | ------- |
| 新      | 新      | 新      | 新      | 新      |

现在构造一个特殊的代理策略 \(\tilde\pi_3\)：

| Token 1 | Token 2 | Token 3 | Token 4 | Token 5 |
| ------- | ------- | ------- | ------- | ------- |
| 旧      | 旧      | **新**  | 旧      | 旧      |

只有第三个 Token 使用当前模型采样，其他位置仍然使用旧模型采样。

它的概率为：

\[ \begin{aligned} \tilde\pi_3(y|x) =&\pi_0(y_1|x)\\ &\times\pi_0(y_2|x,y_1)\\ &\times\pi_\theta(y_3|x,y_1,y_2)\\ &\times\pi_0(y_4|x,y_1,y_2,y_3)\\ &\times\pi_0(y_5|x,y_1,y_2,y_3,y_4) \end{aligned} \]

一般化到第 \(t\) 个位置，就得到公式（50）：

\[ \boxed{ \tilde\pi_t(y|x) = \underbrace{\prod_{s<t}\pi_0(y_s|x,y_{<s})}_{\text{旧模型生成前缀}} \underbrace{\pi_\theta(y_t|x,y_{<t})}_{\text{当前模型生成第 }t\text{ 个词元}} \underbrace{\prod_{s>t}\pi_0(y_s|x,y_{<s})}_{\text{旧模型生成后缀}} } \]

这里要特别注意，后缀虽然由旧模型生成，但它仍然会以当前模型在第 \(t\) 步生成的 Token 为条件。

------

## 5.3 公式（51）：词元级重加权在优化什么？

对于一条长度为 5 的回答，我们一共可以构造 5 个混合策略。

| 代理策略        | Token 1 | Token 2 | Token 3 | Token 4 | Token 5 |
| --------------- | ------- | ------- | ------- | ------- | ------- |
| \(\tilde\pi_1\) | **新**  | 旧      | 旧      | 旧      | 旧      |
| \(\tilde\pi_2\) | 旧      | **新**  | 旧      | 旧      | 旧      |
| \(\tilde\pi_3\) | 旧      | 旧      | **新**  | 旧      | 旧      |
| \(\tilde\pi_4\) | 旧      | 旧      | 旧      | **新**  | 旧      |
| \(\tilde\pi_5\) | 旧      | 旧      | 旧      | 旧      | **新**  |

词元级重加权优化的代理目标，就是这五种混合策略的期望奖励之和。

\[ \boxed{ J_\theta^{\mathrm{token}} = \mathbb E_x \left[ \sum_{t=1}^{L} \mathbb E_{y\sim\tilde\pi_t}[r(y|x)] \right] } \]

这就是公式（51）。

用通俗的话讲：

> 假设旧模型负责完成整个推理过程，现在允许新模型分别接管其中的一个步骤。我们希望新模型在接管每一个步骤时，都能尽可能提高最终奖励。

这个目标与让新模型独立完成所有推理步骤存在一定差异。

也正是这个差异产生了偏差。

------

## 5.4 公式（52）—（54）：为什么这个代理目标能推出词元级重加权？

这是一个非常巧妙的数学推导。

由于 \(\tilde\pi_t\) 和 \(\pi_0\) 只在第 \(t\) 个 Token 的概率上不同，因此：

\[ \frac{\tilde\pi_t(y|x)}{\pi_0(y|x)} = \frac{ \pi_\theta(y_t|x,y_{<t}) }{ \pi_0(y_t|x,y_{<t}) } =w_t \]

其他所有位置的概率都被约掉了。

举例来说：

\[ \frac{ p_1^0p_2^0p_3^\theta p_4^0p_5^0 }{ p_1^0p_2^0p_3^0p_4^0p_5^0 } = \frac{p_3^\theta}{p_3^0} \]

因此，根据重要性采样：

\[ \mathbb E_{y\sim\tilde\pi_t}[r] = \mathbb E_{y\sim\pi_0}[w_tr] \]

将其代入代理目标：

\[ J_\theta^{\mathrm{token}} = \mathbb E_x \mathbb E_{y\sim\pi_0} \left[ \sum_{t=1}^{L}w_tr \right] \]

对其求导：

\[ \nabla_\theta J_\theta^{\mathrm{token}} = \mathbb E_x \mathbb E_{y\sim\pi_0} \left[ \sum_{t=1}^{L}r\nabla_\theta w_t \right] \]

由于旧策略 \(\pi_0\) 是固定的：

\[ \begin{aligned} \nabla_\theta w_t &=\nabla_\theta\frac{\pi_\theta(y_t|x,y_{<t})} {\pi_0(y_t|x,y_{<t})}\\ &=\frac{\nabla_\theta\pi_\theta(y_t|x,y_{<t})} {\pi_0(y_t|x,y_{<t})}\\ &=\frac{\pi_\theta(y_t|x,y_{<t})} {\pi_0(y_t|x,y_{<t})} \nabla_\theta\log\pi_\theta(y_t|x,y_{<t})\\ &=w_tg_t \end{aligned} \]

最终得到：

\[ \boxed{ \nabla_\theta J_\theta^{\mathrm{token}} = \mathbb E_x \mathbb E_{y\sim\pi_0} \left[ r\sum_{t=1}^{L}w_tg_t \right] } \]

这恰好就是公式（48）中的词元级重要性重加权估计量！

所以我们证明了：

**词元级重要性重加权对原始目标的梯度通常有偏，但它可以准确地估计上述代理目标的梯度。**

------

## 5.5 词元级重加权到底引入了什么偏差？

原文提到了两种偏差，分别来自前缀和后缀。

我们用数学推理的例子来理解。

假设模型正在求解一道数学题，推理过程分为三步：

```
第一步：选择解题方法
第二步：执行数学计算
第三步：整理最终答案
```

现在我们希望优化第二步。

词元级重加权所对应的代理策略为：

```
第一步          第二步          第三步
旧模型    →     新模型    →     旧模型
```

真正的当前策略为：

```
第一步          第二步          第三步
新模型    →     新模型    →     新模型
```

### 偏差一：前缀分布不正确

旧模型可能经常选择复杂的代数方法，而新模型更倾向于简单的几何方法。

那么训练数据中的第二步，主要是在旧模型选择的代数方法基础上执行的。

但当前模型实际推理时，可能很少进入这种状态。

也就是说：

\[ P_{\pi_0}(y_{<t}|x) \neq P_{\pi_\theta}(y_{<t}|x) \]

当前模型正在学习如何处理一些自己已经不太会遇到的上下文。

这就是前缀偏差，也可以理解为状态分布偏移。

### 偏差二：后缀的行为不正确

假设新模型在第二步提出了一个很好的思路，但这个思路需要后续模型具备较强的推理能力才能完成。

旧模型可能无法正确完成后续推理，导致最终奖励为 0。

但如果让当前模型继续生成，可能能够得到奖励 1。

这意味着同一个动作，在旧模型和新模型的后续行为下，具有不同的价值。

用强化学习中的 Q 函数表示：

\[ Q^{\pi_0}(s_t,a_t) \neq Q^{\pi_\theta}(s_t,a_t) \]

这就是后缀偏差。

### 为什么模型更新幅度小时，这种方法仍然有效？

如果：

\[ \pi_\theta\approx\pi_0 \]

那么旧模型与当前模型的前缀分布和后续行为都比较接近。

此时词元级代理目标可以比较好地近似原始目标的局部变化。

特别是当：

\[ \pi_\theta=\pi_0 \]

所有重要性权重都为 1：

\[ w_t=1 \]

此时序列级梯度和词元级梯度完全相同：

\[ r\left(\prod_tw_t\right)\sum_tg_t = r\sum_tw_tg_t = r\sum_tg_t \]

这也解释了为什么 PPO 和 GRPO 希望限制当前策略偏离旧策略的程度。

------

# 六、作业题：成对重要性重加权的代理目标

对应原文中的 `derive_surrogate_objectives`。

理解了上面的代理目标之后，这道题其实就是一个自然推广。

## 6.1 题目在做什么？

原来的词元级重加权，每次只替换一个 Token。

现在一次替换两个相邻 Token。

假设回答长度为 6，那么：

| 代理策略               | Token 1 | Token 2 | Token 3 | Token 4 | Token 5 | Token 6 |
| ---------------------- | ------- | ------- | ------- | ------- | ------- | ------- |
| \(\tilde\pi_1^{pair}\) | **新**  | **新**  | 旧      | 旧      | 旧      | 旧      |
| \(\tilde\pi_2^{pair}\) | 旧      | 旧      | **新**  | **新**  | 旧      | 旧      |
| \(\tilde\pi_3^{pair}\) | 旧      | 旧      | 旧      | 旧      | **新**  | **新**  |

因此，每一对 Token 应共同使用一个重要性权重：

\[ W_t^{\mathrm{pair}}=w_{2t-1}w_{2t} \]

## 6.2 构造代理策略

假设序列长度 \(L\) 为偶数，定义：

\[ p_s^\theta=\pi_\theta(y_s|x,y_{<s}) \]\[ p_s^0=\pi_0(y_s|x,y_{<s}) \]

那么第 \(t\) 个成对代理策略为：

\[ \boxed{ \tilde\pi_t^{\mathrm{pair}}(y|x) = \left(\prod_{s=1}^{2t-2}p_s^0\right) p_{2t-1}^\theta p_{2t}^\theta \left(\prod_{s=2t+1}^{L}p_s^0\right) } \]

所以对应的代理目标为：

\[ \boxed{ J_\theta^{\mathrm{pair}} = \mathbb E_{x\sim\rho} \left[ \sum_{t=1}^{L/2} \mathbb E_{y\sim\tilde\pi_t^{\mathrm{pair}}} [r(y|x)] \right] } \]

这就是题目要求的答案。

## 6.3 推导过程

由于：

\[ \frac{\tilde\pi_t^{\mathrm{pair}}(y|x)} {\pi_0(y|x)} = \frac{p_{2t-1}^\theta p_{2t}^\theta} {p_{2t-1}^0p_{2t}^0} \]

利用重要性采样：

\[ J_\theta^{\mathrm{pair}} = \mathbb E_x\mathbb E_{y\sim\pi_0} \left[ \sum_{t=1}^{L/2} \frac{p_{2t-1}^\theta p_{2t}^\theta} {p_{2t-1}^0p_{2t}^0} r(y|x) \right] \]

然后求导：

\[ \begin{aligned} \nabla_\theta J_\theta^{\mathrm{pair}} = \mathbb E_x\mathbb E_{y\sim\pi_0} \Bigg[ \sum_{t=1}^{L/2} &r(y|x) \frac{p_{2t-1}^\theta p_{2t}^\theta} {p_{2t-1}^0p_{2t}^0}\\ &\cdot\nabla_\theta \log(p_{2t-1}^\theta p_{2t}^\theta) \Bigg] \end{aligned} \]

这恰好就是公式（55）的期望形式。

### 这道题背后更深层的意义

实际上，我们可以把重要性重加权推广到任意长度的连续 Token 块。

| 重加权方式     | 每次使用当前策略的位置数量 |
| -------------- | -------------------------- |
| Token-level    | 1                          |
| Pair-level     | 2                          |
| Block-level    | \(K\)                      |
| Sequence-level | \(L\)                      |

当 \(K=1\) 时，就是词元级重加权。

当 \(K=L\) 时，就恢复了完整的序列级重要性采样。

较大的块能够校正更多位置之间的分布变化，但也会引入更多概率比连乘，通常会增加方差风险。这提供了一个理解偏差与方差权衡的视角。

------

# 七、6.2.2 PPO 与 GRPO 的裁剪机制（Clipping）

现在我们已经通过词元级重要性采样解决了部分方差问题。

但仍然存在两个风险：

1. 单个 Token 的重要性权重依然可能非常大。
2. 如果在旧数据上连续训练太多次，当前模型会逐渐远离旧模型，代理目标的偏差会更加严重。

因此，我们希望限制每批数据能够推动模型发生的变化。

这就是裁剪机制的动机。

------

## 7.1 公式（56）：不进行裁剪的 GRPO 目标

在介绍裁剪之前，先回顾 GRPO 的优势函数。

GRPO 会对同一个 Prompt 生成 \(G\) 条回答，然后计算组内奖励的均值和标准差。

优势函数为：

\[ \boxed{ A^{(i,j)} = \frac{r(y^{(i,j)}|x^{(i)})-\mu_i} {\operatorname{std}_i} } \]

其中：

- \(i\) 表示第几个 Prompt。
- \(j\) 表示这个 Prompt 下的第几条回答。
- \(B\) 表示 Prompt 的数量。
- \(G\) 表示每个 Prompt 生成的回答数量。
- \(\mu_i\) 表示组内平均奖励。
- \(\operatorname{std}_i\) 表示组内奖励标准差。

例如同一个问题有四条回答：

| 回答 | Reward | Advantage |
| ---- | ------ | --------- |
| A    | 1      | +1        |
| B    | 1      | +1        |
| C    | 0      | -1        |
| D    | 0      | -1        |

这里使用总体标准差，因此均值为 \(0.5\)，标准差为 \(0.5\)。

优势可以理解为：

> 这条回答相对于同一个问题的其他回答，表现得有多好？

- \(A>0\)，希望提高该回答的生成概率。
- \(A<0\)，希望降低该回答的生成概率。
- \(A=0\)，这条回答没有提供梯度信号。

定义：

\[ w_t^{(i,j)} = \frac{\pi_\theta(y_t^{(i,j)}|x^{(i)},y_{<t}^{(i,j)})} {\pi_0(y_t^{(i,j)}|x^{(i)},y_{<t}^{(i,j)})} \]

那么公式（56）可以简化为：

\[ \boxed{ J_{\mathrm{noclip}} = \frac1{BG} \sum_{i=1}^B\sum_{j=1}^G \frac1{L_{ij}} \sum_{t=1}^{L_{ij}}A^{(i,j)}w_t^{(i,j)} } \]

先忽略所有平均操作，只看单个 Token：

\[ \boxed{J_t=Aw_t} \]

对其求梯度：

\[ \nabla_\theta J_t = Aw_t\nabla_\theta\log\pi_\theta(y_t|x,y_{<t}) \]

这就是加入优势函数的词元级重要性重加权策略梯度。

原文中的各种求和、平均、长度归一化，都是在这个基础上进行的。

------

## 7.2 为什么需要裁剪？

假设某个 Token 的优势为：

\[ A=1 \]

表示它来自一条表现较好的回答。

旧模型给这个 Token 的概率为：

\[ \pi_0(y_t|s_t)=0.2 \]

随着训练进行：

| 训练阶段     | 当前概率 | 概率比 \(w_t\) | 目标 \(Aw_t\) |
| ------------ | -------- | -------------- | ------------- |
| 初始         | 0.20     | 1.0            | 1.0           |
| 第一次更新后 | 0.22     | 1.1            | 1.1           |
| 第二次更新后 | 0.24     | 1.2            | 1.2           |
| 第三次更新后 | 0.30     | 1.5            | 1.5           |
| 第四次更新后 | 0.50     | 2.5            | 2.5           |

由于我们希望最大化目标函数：

\[ J_t=Aw_t \]

在 \(A>0\) 时，模型始终有动力继续提高这个 Token 的概率。

问题在于，这个优势是基于旧模型生成的数据计算的。

当模型已经发生很大变化时，旧数据提供的信息可能已经不够可靠。

因此，PPO 引入了一个机制：

**如果模型已经沿着期望方向变化了足够多，就停止该样本继续推动这种变化。**

------

## 7.3 公式（57）：PPO 的裁剪目标

PPO 裁剪目标为：

\[ \boxed{ J_t^{\mathrm{clip}} = \min\left( w_tA, \operatorname{clip}(w_t,1-\varepsilon,1+\varepsilon)A \right) } \]

假设：

\[ \varepsilon=0.2 \]

那么裁剪区间就是：

\[ [0.8,1.2] \]

其中：

\[ \operatorname{clip}(w,0.8,1.2) = \begin{cases} 0.8 & w<0.8\\ w & 0.8\leq w\leq1.2\\ 1.2 & w>1.2 \end{cases} \]

这里最容易让人困惑的是外面的 \(\min\)。

为什么不直接写成：

\[ A\operatorname{clip}(w,0.8,1.2) \]

要理解这个问题，需要分别讨论正优势和负优势。

------

## 7.4 情况一：正优势 \(A>0\)

假设：

\[ A=1 \]

此时我们希望提高这个 Token 的概率。

目标函数为：

\[ J_t=\min(w_t,\operatorname{clip}(w_t,0.8,1.2)) \]

化简得到：

\[ \boxed{ J_t=\min(w_t,1.2) } \]

| \(w_t\) | 原始目标 | 裁剪后候选目标 | 最终目标 | 是否继续产生梯度 |
| ------- | -------- | -------------- | -------- | ---------------- |
| 0.5     | 0.5      | 0.8            | 0.5      | 是               |
| 0.9     | 0.9      | 0.9            | 0.9      | 是               |
| 1.0     | 1.0      | 1.0            | 1.0      | 是               |
| 1.1     | 1.1      | 1.1            | 1.1      | 是               |
| 1.5     | 1.5      | 1.2            | 1.2      | 否               |
| 2.0     | 2.0      | 1.2            | 1.2      | 否               |

当 \(w_t>1.2\) 时：

\[ J_t=1.2 \]

是一个常数。

因此：

\[ \nabla_\theta J_t=0 \]

可以这样理解：

> 这个 Token 来自一个好回答，你已经把它的概率提高了超过 20%，这条训练信号暂时就够了。

但是，如果 \(w_t=0.5\)，说明一个好回答中的 Token 概率反而降低了。

此时模型仍然应该获得梯度，把概率提高回来。

所以正优势下只需要裁剪上界。

------

## 7.5 情况二：负优势 \(A<0\)

假设：

\[ A=-1 \]

此时我们希望降低这个 Token 的概率。

目标函数为：

\[ J_t=\min(-w_t,-\operatorname{clip}(w_t,0.8,1.2)) \]

注意，乘负数之后大小关系会反转。

因此：

\[ \boxed{ J_t=-\max(w_t,0.8) } \]

| \(w_t\) | 原始目标 | 裁剪后候选目标 | 最终目标 | 是否继续产生梯度 |
| ------- | -------- | -------------- | -------- | ---------------- |
| 0.3     | -0.3     | -0.8           | -0.8     | 否               |
| 0.5     | -0.5     | -0.8           | -0.8     | 否               |
| 0.9     | -0.9     | -0.9           | -0.9     | 是               |
| 1.0     | -1.0     | -1.0           | -1.0     | 是               |
| 1.5     | -1.5     | -1.2           | -1.5     | 是               |
| 2.0     | -2.0     | -1.2           | -2.0     | 是               |

当 \(w_t<0.8\) 时：

\[ J_t=-0.8 \]

同样是常数，因此梯度为零。

可以这样理解：

> 这个 Token 来自一个差回答，你已经把它的概率降低了超过 20%，暂时不用继续惩罚它了。

但是，如果一个差回答中的 Token 概率反而提高了，说明模型正在朝着错误的方向变化。

此时仍然需要产生梯度进行纠正。

------

## 7.6 为什么 PPO 要使用 min？

现在就可以理解公式（58）了。

\[ \boxed{ J_t^{\mathrm{clip}} = \begin{cases} A\min(w_t,1+\varepsilon) & A\geq0\\ A\max(w_t,1-\varepsilon) & A<0 \end{cases} } \]

PPO 的核心逻辑可以总结为：

|        | 概率过度降低 | 概率正常变化 | 概率过度提高 |
| ------ | ------------ | ------------ | ------------ |
| 正优势 | 继续纠正 ↑   | 继续提高 ↑   | 停止推动     |
| 负优势 | 停止推动     | 继续降低 ↓   | 继续纠正 ↓   |

**PPO 只裁剪沿着有利方向发生的过度变化，同时保留纠正错误方向的梯度。**

如果直接使用双向 `clip`，当一个好动作的概率降低太多时，它也会进入常数区域，模型反而失去了纠正它的梯度。

外面的 \(\min\) 正是为了避免这个问题。

还需要注意一个很常见的误解：

PPO 的裁剪并没有严格保证：

\[ 0.8\leq\frac{\pi_\theta}{\pi_0}\leq1.2 \]

它只是让某些样本的目标函数进入平坦区域。

由于神经网络参数是共享的，其他 Token 和其他样本产生的梯度，仍然可能使这个 Token 的概率进一步发生变化。

------

# 八、公式（59）—（60）：从梯度角度理解裁剪

前面讨论的是目标函数，现在来看实际的梯度。

未裁剪时：

\[ \nabla_\theta J_t = Aw_tg_t \]

裁剪后：

\[ \boxed{ \nabla_\theta J_t^{\mathrm{clip}} = \operatorname{mask}_tAw_tg_t } \]

其中：

\[ \operatorname{mask}_t = \begin{cases} \mathbf1\{w_t<1+\varepsilon\} & A\geq0\\ \mathbf1\{w_t>1-\varepsilon\} & A<0 \end{cases} \]

这里的 \(\mathbf1\) 是指示函数。

\[ \mathbf1\{\text{条件}\} = \begin{cases} 1 & \text{条件成立}\\ 0 & \text{条件不成立} \end{cases} \]

以 \(\varepsilon=0.2\) 为例。

假设一条高奖励回答：

\[ A=1 \]

包含五个 Token：

| Token   | \(w_t\) | Mask | 梯度系数 \(Aw_t\cdot mask\) |
| ------- | ------- | ---- | --------------------------- |
| Token 1 | 0.7     | 1    | 0.7                         |
| Token 2 | 1.1     | 1    | 1.1                         |
| Token 3 | 1.5     | 0    | 0                           |
| Token 4 | 0.9     | 1    | 0.9                         |
| Token 5 | 2.0     | 0    | 0                           |

其中 Token 3 和 Token 5 的概率已经提高得比较多，因此它们在这项损失中的局部梯度为零。

最终梯度为：

\[ \hat g= 0.7g_1+1.1g_2+0g_3+0.9g_4+0g_5 \]

这样就能从梯度层面理解 PPO 的裁剪机制。

------

# 九、如何在 PyTorch 中实现？

对应原文中的 `compute_policy_gradient_loss_off_policy` 作业。

## 9.1 为什么要保存 old_log_probs？

旧模型生成回答时，我们需要保存它对每个已生成 Token 给出的对数概率。

例如：

```
old_log_probs = [
    -1.2,
    -0.8,
    -2.1,
    -0.5,
]
```

随着训练进行，我们重新使用当前模型对同一条回答计算对数概率：

```
log_probs = [
    -1.1,
    -0.9,
    -1.8,
    -0.6,
]
```

注意，两次计算使用的是完全相同的 Prompt 和回答 Token。

变化的是模型参数。

重要性权重为：

\[ w_t= \frac{\pi_\theta(y_t|s_t)} {\pi_0(y_t|s_t)} \]

利用指数和对数之间的关系：

\[ \boxed{ w_t= \exp\left( \log\pi_\theta(y_t|s_t) - \log\pi_0(y_t|s_t) \right) } \]

对应代码：

```
ratio = torch.exp(log_probs - old_log_probs)
```

这也是为什么 PPO、GRPO 的代码中经常出现：

```
ratio = (log_probs - old_log_probs).exp()
```

这行代码计算的就是重要性权重。

------

## 9.2 实现 noclip

公式为：

\[ J_t=w_tA \]

由于 PyTorch 优化器默认执行梯度下降，而我们需要最大化目标函数，因此：

\[ \mathcal L_t=-w_tA \]

代码：

```
ratio = torch.exp(log_probs - old_log_probs.detach())

loss = -ratio * advantages
```

------

## 9.3 实现 GRPO Clip

对应公式（57）：

```
ratio = torch.exp(log_probs - old_log_probs.detach())

clipped_ratio = torch.clamp(
    ratio,
    min=1.0 - cliprange,
    max=1.0 + cliprange,
)

objective_1 = ratio * advantages
objective_2 = clipped_ratio * advantages

loss = -torch.minimum(objective_1, objective_2)
```

这里不需要手动实现公式（60）中的 Mask。

PyTorch 会通过自动微分计算相应的梯度。

------

## 9.4 一个完整的核心实现示例

假设：

- `log_probs` 的形状为 `[N, L]`。
- `old_log_probs` 的形状为 `[N, L]`。
- `advantages` 的形状为 `[N]`。
- `response_mask` 的形状为 `[N, L]`。
- \(N=BG\)。

```
import torch


def compute_policy_gradient_loss(
    log_probs,
    old_log_probs,
    advantages,
    response_mask,
    importance_reweighting_method="grpo",
    cliprange=0.2,
):
    # [N] -> [N, 1]
    advantages = advantages.detach().unsqueeze(-1)

    # Token-level importance ratio
    ratio = torch.exp(
        log_probs - old_log_probs.detach()
    )

    if importance_reweighting_method == "noclip":
        objective = ratio * advantages

    elif importance_reweighting_method == "grpo":
        clipped_ratio = torch.clamp(
            ratio,
            1.0 - cliprange,
            1.0 + cliprange,
        )

        objective = torch.minimum(
            ratio * advantages,
            clipped_ratio * advantages,
        )

    else:
        raise ValueError(
            f"Unknown method: {importance_reweighting_method}"
        )

    # Only include response tokens
    token_loss = -objective * response_mask

    # Normalize each response by its length
    lengths = response_mask.sum(dim=-1).clamp_min(1)

    sequence_loss = token_loss.sum(dim=-1) / lengths

    # Average over responses
    return sequence_loss.mean()
```

这是按照原文公式（56）和（57）编写的教学示例，具体作业接口和返回值需要与项目中的 Adapter 保持一致。

### 为什么 old_log_probs 必须 detach？

因为在求导时：

\[ w_t=\frac{\pi_\theta}{\pi_0} \]

分母 \(\pi_0\) 代表固定的旧策略。

我们只希望梯度通过分子传播。

训练时还必须注意，`old_log_probs` 应该对应生成数据时的模型，并且在这一批数据的所有更新过程中保持不变。

如果每次更新后都使用最新模型重新覆盖旧概率，那么重要性权重就无法衡量相对于原始采样策略的变化。

### 一个很有意思的问题

第一次更新时：

\[ \pi_\theta=\pi_0 \]

因此：

\[ w_t=1 \]

那么是不是梯度也为零？

并不会。

因为虽然当前数值为 1，但分母被冻结了：

\[ \nabla_\theta \frac{\pi_\theta}{\operatorname{stopgrad}(\pi_0)} = w_t\nabla_\theta\log\pi_\theta \]

当 \(w_t=1\) 时：

\[ \nabla_\theta w_t = \nabla_\theta\log\pi_\theta \]

因此第一次更新恰好恢复普通的同策略梯度。

这一点对于理解 PPO 和 GRPO 的代码非常重要。

------

# 十、公式（61）：CISPO 与 GRPO 有什么区别？

原文接下来介绍了 CISPO 的一种简化形式。

先回顾 GRPO 裁剪后的梯度：

\[ \hat g_{\mathrm{GRPO}} = \operatorname{mask}_t w_t A g_t \]

当某个 Token 进入裁剪区域时，它可能直接失去梯度。

CISPO 采用了另一种做法，直接限制梯度估计量中的重要性权重。

按照原文公式（61）：

\[ \boxed{ \hat g_{\mathrm{CISPO}} = \min(w_t,1+\varepsilon)Ag_t } \]

假设：

\[ A=1,\qquad w_t=2,\qquad\varepsilon=0.2 \]

那么：

### 无裁剪

\[ \hat g=2g_t \]

### GRPO

由于：

\[ w_t>1.2 \]

所以：

\[ \hat g=0 \]

### CISPO

\[ \hat g=1.2g_t \]

可以理解为：

- GRPO 认为这个 Token 已经更新得足够多了，停止它的直接梯度。
- CISPO 认为这个 Token 仍然可以继续学习，但限制它的梯度权重。

因此，CISPO 可以保留更多的训练信号。

## 如何实现 CISPO？

由于 CISPO 直接裁剪的是梯度系数，其实现方式需要特别注意：

```
ratio = torch.exp(log_probs - old_log_probs)

clipped_ratio = ratio.clamp(max=1.0 + cliprange)

loss = (
    -clipped_ratio.detach()
    * advantages
    * log_probs
)
```

为什么这里要 `detach()`？

因为我们希望得到的梯度是：

\[ -\min(w_t,1+\varepsilon) A\nabla_\theta\log\pi_\theta \]

所以需要将裁剪后的权重视为常数系数。

如果直接写成：

```
loss = -clipped_ratio * advantages
```

那么权重超过上界时，`clamp` 的梯度就会变成零，无法实现公式（61）希望保留的非零梯度。

这是 GRPO 和 CISPO 在代码实现中的关键区别。

------

# 十一、6.3 GSPO：序列级重要性重加权

现在回到之前的问题。

词元级重加权虽然降低了方差，但存在一些局限：

- 每个 Token 使用不同的权重。
- 前缀和后缀的策略分布没有得到完整校正。
- 同一条回答中的不同 Token，可能出现一部分被裁剪、另一部分继续更新的现象。

然而，很多 LLM 强化学习任务的奖励是针对整条回答给出的。

例如一道数学题，最终答案正确就得到奖励 1，错误就得到奖励 0。

那么一个很自然的想法是：

**既然奖励是序列级的，能否让整条序列共享同一个重要性权重和裁剪判断？**

这就是 GSPO 的基本思路。

GSPO 的全称是 Group Sequence Policy Optimization。

------

## 11.1 公式（63）：使用几何平均

原始序列级重要性权重为：

\[ W=\prod_{t=1}^{L}w_t \]

前面已经知道，这种连乘可能导致权重过大或者过小。

因此，GSPO 对它取 \(L\) 次方根：

\[ \boxed{ s= \left(\prod_{t=1}^{L}w_t\right)^{1/L} } \]

这其实就是几何平均数（Geometric Mean）。

例如：

\[ w_1=1.2,\quad w_2=1.5,\quad w_3=0.8 \]

完整序列重要性权重：

\[ W=1.2\times1.5\times0.8=1.44 \]

GSPO 权重：

\[ s=1.44^{1/3}\approx1.129 \]

再考虑之前所有 Token 概率比均为 \(1.01\) 的例子。

\[ W=1.01^{1000}\approx20959 \]

而 GSPO：

\[ s=(1.01^{1000})^{1/1000}=1.01 \]

这样就缓解了序列长度带来的指数放大问题。

不过，需要注意，取几何平均后：

\[ s\neq\frac{\pi_\theta(y|x)}{\pi_0(y|x)} \]

因此 GSPO 依然是有偏的代理优化方法，并没有恢复严格的序列级重要性采样无偏性。

------

## 11.2 GSPO 为什么使用几何平均，而不是算术平均？

这是一个非常值得思考的问题。

假设两个 Token 的重要性权重分别为：

\[ w_1=2,\qquad w_2=0.5 \]

第一个 Token 的概率提高到了原来的两倍，第二个 Token 的概率降低到了原来的一半。

整条回答的概率比为：

\[ W=2\times0.5=1 \]

说明完整回答的生成概率没有发生变化。

如果使用算术平均：

\[ \frac{2+0.5}{2}=1.25 \]

看起来似乎整条回答的概率提高了。

如果使用几何平均：

\[ \sqrt{2\times0.5}=1 \]

就保留了整条回答概率不变的性质。

这是因为序列概率天然具有乘法结构。

几何平均与这种结构更加匹配。

------

## 11.3 GSPO 的另一种表达形式

利用：

\[ a^b=\exp(b\log a) \]

可以得到：

\[ \begin{aligned} s &=\left(\prod_{t=1}^{L}w_t\right)^{1/L}\\ &=\exp\left( \frac1L\sum_{t=1}^{L}\log w_t \right)\\ &=\exp\left( \frac1L\sum_{t=1}^{L} \left[ \log\pi_\theta(y_t|s_t) -\log\pi_0(y_t|s_t) \right] \right) \end{aligned} \]

因此：

\[ \boxed{ s=\exp\left( \operatorname{mean}_t (\log\pi_\theta-\log\pi_0) \right) } \]

这也是实际编写代码时更加稳定的计算方式。

```
log_ratio = log_probs - old_log_probs

sequence_ratio = torch.exp(
    log_ratio.mean(dim=-1)
)
```

对于包含 Padding 的变长序列，需要使用 Mask 进行平均。

```
log_ratio = log_probs - old_log_probs.detach()

lengths = response_mask.sum(dim=-1).clamp_min(1)

mean_log_ratio = (
    (log_ratio * response_mask).sum(dim=-1)
    / lengths
)

sequence_ratio = mean_log_ratio.exp()
```

------

## 11.4 公式（62）：GSPO 如何裁剪？

GRPO 的裁剪目标针对每一个 Token：

\[ J_{\mathrm{GRPO}} = \frac1L \sum_{t=1}^{L} \min\left( Aw_t, A\operatorname{clip}(w_t) \right) \]

而 GSPO 对整条序列进行一次裁剪：

\[ \boxed{ J_{\mathrm{GSPO}} = \min\left( As, A\operatorname{clip}(s) \right) } \]

假设一条正优势回答有四个 Token：

\[ A=1 \]

重要性权重分别为：

\[ [1.5,\ 0.8,\ 1.1,\ 0.9] \]

设裁剪参数：

\[ \varepsilon=0.2 \]

### GRPO

分别判断每个 Token 是否需要裁剪。

```
Token          1       2       3       4

权重          1.5     0.8     1.1     0.9

梯度状态       ×       ✓       ✓       ✓
```

Token 1 因为超过 1.2，其直接梯度被屏蔽。

### GSPO

先计算整条回答的几何平均：

\[ s=(1.5\times0.8\times1.1\times0.9)^{1/4} \]\[ s\approx1.044 \]

由于它仍然处于裁剪区间中，所以整条回答都保留梯度。

```
Token          1       2       3       4

共享权重      1.044   1.044   1.044   1.044

梯度状态       ✓       ✓       ✓       ✓
```

如果整条回答的共享权重超过裁剪上界且优势为正，则整条回答的直接梯度都会被屏蔽。

这就是 GRPO 与 GSPO 最直观的区别。

### 动手观察一下

下面可以修改两个 Token 的概率比，并切换正优势和负优势，观察不同方法实际保留的梯度。正负号表示对相应 Token 对数概率的推动方向，数值表示推动强度。

​    

尤其可以尝试让一个 Token 的概率比很大、另一个很小，观察 GSPO 如何通过整条序列的几何平均进行统一判断。

------

## 11.5 公式（64）—（65）：为什么 GSPO 会自动进行长度归一化？

这一部分容易被忽略，但数学上非常漂亮。

暂时忽略裁剪，单条回答的 GSPO 目标为：

\[ J=As \]

其中：

\[ s=\exp\left( \frac1L\sum_{t=1}^{L} (\log\pi_\theta(y_t|s_t)-\log\pi_0(y_t|s_t)) \right) \]

对其求导：

\[ \nabla_\theta J=A\nabla_\theta s \]

利用指数函数求导法则：

\[ \nabla_\theta e^{f(\theta)} = e^{f(\theta)}\nabla_\theta f(\theta) \]

得到：

\[ \begin{aligned} \nabla_\theta s &= s\nabla_\theta \left[ \frac1L\sum_{t=1}^{L} (\log\pi_\theta-\log\pi_0) \right]\\ &= s\frac1L\sum_{t=1}^{L} \nabla_\theta\log\pi_\theta(y_t|s_t) \end{aligned} \]

因为旧模型的对数概率对当前参数的梯度为零。

最终：

\[ \boxed{ \nabla_\theta J_{\mathrm{GSPO}} = As\frac1L \sum_{t=1}^{L} \nabla_\theta\log\pi_\theta(y_t|s_t) } \]

这就是公式（65）。

观察其中的：

\[ \frac1L \]

它来自于几何平均中的 \(1/L\) 次方。

因此，GSPO 在求导的过程中，自然产生了序列长度归一化。

对于 GRPO，我们需要显式地将 Token 的目标相加后除以序列长度。

对于 GSPO，这个归一化已经包含在序列权重的定义中，因此不应该在目标外面再额外除一次 \(L\)。

------

## 11.6 原文最后一句是什么意思？

原文提到：

> 如果你想把 GSPO 用于采用常数归一化的强化学习算法，需要改变序列级重要性权重中的指数。

假设我们希望使用常数 \(C\) 进行归一化，希望得到：

\[ \hat g = As_C\frac1C\sum_{t=1}^{L}g_t \]

那么可以定义：

\[ \boxed{ s_C= \left(\prod_{t=1}^{L}w_t\right)^{1/C} } \]

同样地：

\[ \nabla_\theta s_C = s_C\frac1C\sum_{t=1}^{L}g_t \]

这样梯度中的长度归一化就从 \(1/L\) 变成了 \(1/C\)。

不过改变指数后，序列权重的数值分布也会发生变化，需要相应考虑裁剪范围和训练稳定性。

------

# 十二、把所有方法统一起来理解

现在我们已经学习了原文中的所有主要方法。

为了方便比较，统一定义：

\[ w_t=\frac{\pi_\theta(y_t|s_t)}{\pi_0(y_t|s_t)} \]\[ g_t=\nabla_\theta\log\pi_\theta(y_t|s_t) \]\[ W=\prod_{t=1}^{L}w_t \]\[ s=W^{1/L} \]

暂时省略外层期望和公共归一化系数，使用 \(A\) 表示固定的训练信号。

### 1. 朴素异策略梯度

\[ \hat g=A\sum_tg_t \]

直接使用旧数据，没有进行分布校正。

### 2. 序列级重要性采样

\[ \hat g=AW\sum_tg_t \]

所有 Token 共享完整序列的重要性权重。

### 3. 词元级重要性采样

\[ \hat g=A\sum_tw_tg_t \]

每个 Token 使用自己的重要性权重。

### 4. GRPO

\[ \hat g=A\sum_t \operatorname{mask}_tw_tg_t \]

对每个 Token 分别判断是否停止梯度。

### 5. CISPO（原文简化形式）

\[ \hat g=A\sum_t \min(w_t,1+\varepsilon)g_t \]

限制每个 Token 的梯度权重，保留非零梯度。

### 6. GSPO

\[ \hat g=A\operatorname{mask}_{seq} s\sum_tg_t \]

整条回答共享几何平均权重和裁剪判断。

------

## 十三、为什么上一条回答中说 PPO 是 On-Policy，这里又说它是 Off-Policy？

这是一个很容易产生困惑的问题。

上一条回答中，我按照强化学习领域通常的算法分类，将 PPO 列为 On-Policy 算法。你贴出的这份材料则从每一次参数更新的采样分布是否一致来讨论异策略问题。

两种说法的观察粒度不同。

PPO 的典型训练过程为：

```
使用当前模型收集数据
         ↓
冻结采样策略 π_old
         ↓
在该批数据上进行多次更新
         ↓
丢弃旧数据
         ↓
重新采集数据
```

从算法整体来看，PPO 依赖近期策略生成的新鲜数据，通常被归类为 On-Policy 或 Near On-Policy。

但从每一个 Mini-batch 的梯度估计来看，只要已经发生参数更新，就可能出现：

\[ \pi_\theta\neq\pi_{\mathrm{old}} \]

因此，批次内部后续更新存在异策略问题，需要通过重要性权重和裁剪来处理。

而 DQN、SAC 等典型的 Off-Policy 算法，可以长期保存和利用大量历史策略的数据。

所以，你贴出的材料主要研究的是**同一个推理批次内部多次参数更新所引入的异策略问题**。

------

# 十四、整节内容最重要的总结

我认为这一节最值得掌握的是下面五点。

**第一，异策略问题的根源是采样分布发生了变化。**

\[ \pi_0\neq\pi_\theta \]

旧模型生成的数据无法直接准确代表当前模型的行为。

**第二，重要性采样通过概率比校正分布。**

\[ w=\frac{\pi_\theta}{\pi_0} \]

它解决了分布偏差问题，但可能带来高方差。

**第三，LLM 的自回归结构使完整的重要性采样尤其困难。**

\[ W=\prod_tw_t \]

长序列中的概率比连乘可能导致权重爆炸或衰减。

**第四，词元级重加权是一种偏差与方差之间的权衡。**

\[ W\sum_tg_t \quad\longrightarrow\quad \sum_tw_tg_t \]

它降低了长序列连乘带来的方差风险，但只校正当前位置的概率，留下了前缀和后缀的分布偏差。

**第五，GRPO、CISPO 和 GSPO 提供了不同的稳定训练思路。**

- **GRPO** 逐 Token 判断是否停止当前样本的梯度。
- **CISPO** 直接限制重要性权重对梯度的放大程度。
- **GSPO** 通过几何平均构造序列级共享权重，统一处理整条回答。

归根结底，这一整节都在研究同一个问题：

> **如何在尽可能少地重新生成昂贵的 LLM 样本的同时，利用已有样本进行尽可能多的有效参数更新，并控制由此引入的梯度偏差、方差和训练不稳定性。**
