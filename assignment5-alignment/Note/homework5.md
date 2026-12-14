# CS336 作业五（对齐）书面报告

**模型与数据**：OLMo-2-0425-1B，GSM8K（训练集 `data/gsm8k/train.jsonl`，验证集 `data/gsm8k/test.jsonl`）。

**完成情况**：

| 题目 | 状态 |
|---|---|
| `prompting_baselines` | 已完成（§3） |
| `baseline_calcs` | 已完成（§4.1） |
| 4.2 节各实现题（分词、对数概率、奖励、组内归一化、损失、汇总、训练步骤） | 代码已完成，`tests/test_grpo.py` 中对应测试通过 |
| `grpo_experiments_standard_on_policy` | 已完成（§4.3），4 个 seed |
| `grpo_learning_rate` | 已完成（§4.4），3 个学习率，共 8 次运行 |
| `grpo_prompt_ablation` | **实验未做**，见文末"待完成" |
| `think_about_length_normalization`、`think_about_rft`、`derive_difficulty_reweightings`、`think_about_advantage_normalization` | 已完成（§5，书面题） |
| 5.x 实现题与 `grpo_experiments_variants_on_policy` | **未做** |
| `derive_surrogate_objectives`、`think_about_importance_reweighting` | 已完成（§6，书面题） |
| 6.x 实现题与 `grpo_experiments_off_policy` | **未做** |

---

# §3 提示基线

## Problem (prompting_baselines)：OLMo-2-0425-1B 在 GSM8K 上的 prompting 基线

**设置**：GSM8K 测试集全部 1319 题；vLLM 采样 `temperature=1.0, top_p=1.0, max_tokens=512, seed=0`，每题 1 个样本；
`r1_zero` 与 `r1_zero_three_shot` 以 `</answer>` 为 stop 串（保留在输出中），`question_only` 不设 stop。
`question_only` 用 `question_only_reward_fn`（解析最后一个 `\boxed{}`），两个 r1_zero 系列用 `r1_zero_reward_fn`。
原始输出：`outputs/prompting_baselines-20261204-153134-200230/`。

### (a) 评测指标与解析失败分析

| prompt | ① 格式 1、答案 1 | ② 格式 1、答案 0 | ③ 格式 0、答案 0 | 准确率 | 被 512 token 截断 | 回答长度中位数 |
|---|---:|---:|---:|---:|---:|---:|
| question_only | 3 | 215 | 1101 | **0.23%** | 474 (35.9%) | 241 tok |
| r1_zero | 1 | 817 | 501 | **0.08%** | 22 (1.7%) | 77 tok |
| r1_zero_three_shot | 245 | 1008 | 66 | **18.57%** | 4 (0.3%) | 98 tok |

**第 ② 类（格式对、答案错）中有多少其实是对的？** 每种 prompt 先随机抽 12 条（`random.seed(0)`）人工检查；
再用"`<answer>` 中最后一个数字 == 标准答案"做启发式筛选，并人工逐条核对筛出的候选。

- **r1_zero**：随机 12 条中 **0 条**是解析问题——全部是真错（如 `The cost for the sessions is 125 * 12 = $1500.`，GT 3000）。
  但启发式在全部 817 条中筛出 64 条候选，人工核对其中 15 条，**14 条确实答对**，只是把答案写成了整句话，例如
  `<answer> Together, Lily and Amy have 50 + 70 = 120 friends. </answer>`（GT 120）、
  `...the total weight of all the marbles is 78 * 2 = 156 kgs. </answer>`（GT 156）。
  剩下 1 条（#216）末尾数字对，但推理不成立。估计 ② 类里约 55–60 条（~7%）是"对了但没解析出来"；
  若都算对，准确率也只从 0.08% 升到约 4–5%。根本原因：818 条格式正确的回答里，只有 12 条的 `<answer>` 是纯数字。
- **r1_zero_three_shot**：随机 12 条中 **0 条**是解析问题，都是计算或理解错误（如 `18` vs GT 27、`-7` vs GT 9）。
  启发式筛出 11 条，人工核对后 **9 条确实正确**但没通过：带单位（`2 trips`、`5 books each`、`300 tons`）、
  多了括号（`15 ]`、`-3 ]`）或整句（`So Bethany ran 10 - 5 = 5 more laps than Quinn.`）；
  另 2 条不算对（`-$60` vs GT 60 符号错；`12 <rt> TOOTPICKS </rt> 8` 是乱码）。
  解析失败只占 ② 类的 ~1%，修正后准确率约 19.3%。
- **question_only**：② 类 215 条中，启发式只筛出 2 条，都是巧合（数字出现在无关文本里），**0 条**是解析问题。
  这一类大多是 `\boxed{}` 里内容不对或为空：模型常照抄指令写出空框，比如 `\\boxed{} The final answer is 40.`。
  另外 99 条回答含多个 `\boxed`，而打分取最后一个。

**第 ③ 类（格式错）中有多少其实是对的？**

- **r1_zero**（501 条）。格式错误的构成：
  - 186 条有 `</answer>` 却没有 `<answer>`；
  - 131 条 `</think>` 与 `<answer>` 之间的空白不是恰好一个空格（如 `</think>\n<answer>`）；
  - 84 条缺 `</think>`；
  - 51 条是其他畸形写法（如 `</think>` 后又插入文字、`</think mode="attributes">`）；
  - 27 条有 `</think>` 无 `<answer>`；
  - 22 条被截断。

  启发式筛出 36 条末尾数字正确，人工核对 5 条，基本都是真答对。例如
  `...on Wednesday the depth of the water is (2/3 * 24) = 16 feet. <answer>The tank’s water depth...16 feet.</answer>`
  缺了 `</think>`。所以 ③ 类里大约有 30 多条是内容对、格式不合规。
- **r1_zero_three_shot**（66 条）：启发式筛出的 8 条人工全部核对，都是算对了但格式不合规。
  - 4 条在推理里算出了正确答案，但 `<answer>` 为空或缺失，如 `...So Ali has to pay John $100. </think>`；
  - 2 条把 `</think>` 写成 `</ think>`；
  - 2 条缺少 `</think>`。
- **question_only**（1101 条）：启发式筛出 23 条，人工核对 12 条。约 4 条确实答对了，只是没有 `\boxed`：
  `The final answer is 6.`、`Student: Madison has 270 marbles in total. Teacher: That's right!`；
  其余是数字巧合出现在无关文本里。

**结论**：解析器很严格，但它不是零样本准确率接近 0 的主要原因。即使把"对了但没解析出来"的全算对，
零样本 r1_zero 也只有约 5%，question_only 不到 1%。three-shot 的错误则几乎全是真正的推理或计算错误。

### (b) 各 prompt 下的模型行为

**question_only**：只给题目不足以让 base 模型"答题"，它会把 prompt 当作一段网页文本接着写。
- **行为五花八门**：论坛口吻的闲聊（`It would be awesome if you could explain how you arrived at your solution. A video editing example is here https://youtu.be/...`）、
  分享按钮文案（`Share on your favorite social platforms.`）、自己编新题、伪造 `User:/Assistant:` 或 `Student:/Teacher:` 对话。
- **长度与终止**：回答又长又发散，中位数 241 token，36% 写满 512 被截断，另有 34 条为空。
- **格式**：只有 231 条出现 `\boxed`，85 条把指令 `Please put your final answer within \\boxed{}` 原样复读。
  因为 prompt 文件里是两个反斜杠，模型也照抄出 `\\boxed{}`，133 条带空框。
- **偶尔真的答题**：通常是 `The final answer is 40.` 这种不带框的句子。

**r1_zero（zero-shot）**：系统提示和 `Assistant: <think>` 让模型进入"助手作答"模式。
- **格式**：62% 的回答有完整的 `</think> <answer>` 结构，回答也短得多（中位数 77 token，截断只有 1.7%）。
- **两个问题**：
  1. 没有示例告诉它 `<answer>` 里该写什么。模型几乎总把整句话或算式写进去（818 条里只有 12 条是纯数字），
     这些整句全部判错，比如 `<answer> The selling price of the house is $80,000 + $50,000 = $130,000. </answer>`。
  2. `<think>` 里的推理往往只有一步而且是错的。72 条还会继续编下一轮 `User:`。
- **格式错误五花八门**：缺开标签、空白不对、插入 HTML 片段等。说明模型只是大致模仿标签，并没有可靠掌握格式。

**r1_zero_three_shot（few-shot）**：三个示例大幅塑造了行为。
- **模仿示例**：模型几乎完全模仿示例的格式与语气，`<think>` 中写一段简短算式推理，常以 `So the answer is N` 收尾，
  `<answer>` 中只写数字：1253 条格式正确的回答中 1078 条是纯数字。例如
  `It takes twice as many bolts ... But the total is 2 + 1 = 3. </think> <answer> 3 </answer>`。
- **结果**：格式正确率从 62% 升到 95%，准确率从 0.08% 升到 18.6%。
- **剩下的错误**：主要是推理或计算错误，比如把题意读错、把中间量当成答案。例如 GSM8K 第一题：
  模型算对了每天剩 10 个蛋（`has 10 eggs left (16 - 6)`），却又编出 `the total is 60 eggs`，答 `$120`（GT 18）。

**总结**：prompt 主要塑造的是**输出格式和"是否在答题"**——few-shot 示例比零样本说明有效得多。
但即使格式对了，1B base 模型的单次采样推理正确率也不足 20%，这正是后续用 RL 提升的空间。
零样本 r1_zero 的失败大多是"不知道答案该怎么写"，它的格式失败也能被奖励区分开，
这为 GRPO 从 r1_zero 起步提供了可学习的信号。

### 说明与局限

- **单样本单 seed**：每题只采样 1 次（temperature 1.0），结果有采样噪声。
- **question_only 的同 seed 伪影**：171 条回答起始不同，后面却收敛到逐字相同的一段文字
  （`"\n\nDo not just list concepts, but develop each one in detail ..."`，结尾也相同）。
  怀疑与 vLLM 对整批请求使用同一个 `seed` 有关；另外两个 prompt 没有出现这种现象。
  这些都属于 ③ 类，不影响准确率结论，但会夸大 question_only 的截断比例。
  若要稳妥，可以给每题不同 seed（或 `seed=None`）重跑 question_only 做核对。
- **人工核对是抽样**："对了但没解析出来"的数量是启发式筛选加人工抽查后的估计，不是全量逐条标注。

---

# §4 同策略 GRPO

## Problem (baseline_calcs)：策略梯度估计量的方差

记 $p=\sigma(\theta)$，并用到 $\sigma'(\theta)=p(1-p)$：

$$
\nabla_\theta\log\pi_\theta(1)=\frac{\sigma'(\theta)}{\sigma(\theta)}=1-p,\qquad
\nabla_\theta\log\pi_\theta(0)=\frac{-\sigma'(\theta)}{1-\sigma(\theta)}=-p .
$$

估计量是 $n$ 个独立同分布的 $Z_i$ 的均值，所以方差为 $\operatorname{Var}(Z)/n$，其中 $\operatorname{Var}(Z)=\mathbb E[Z^2]-\mathbb E[Z]^2$。

**(a)** 令 $Z=r(A)\nabla_\theta\log\pi_\theta(A)$。$A=1$ 的概率为 $p$，此时 $Z=1-p$；$A=0$ 时 $r=0$，所以 $Z=0$。于是

$$
\mathbb E[Z]=p(1-p),\qquad \mathbb E[Z^2]=p(1-p)^2,
$$

$$
\operatorname{Var}(Z)=p(1-p)^2-p^2(1-p)^2=p(1-p)^3,
\qquad
\boxed{\operatorname{Var}=\frac{p(1-p)^3}{n}} .
$$

**(b)** 令 $Z=(r(A)-b)\nabla_\theta\log\pi_\theta(A)$。$A=1$ 时 $Z=(1-b)(1-p)$；$A=0$ 时 $Z=(-b)(-p)=bp$。

- 均值：$\mathbb E[Z]=p(1-b)(1-p)+(1-p)\,bp=p(1-p)$，与 $b$ 无关，符合"基线不改变期望"。
- 二阶矩：$\mathbb E[Z^2]=p(1-b)^2(1-p)^2+(1-p)b^2p^2=p(1-p)\bigl[(1-b)^2(1-p)+b^2p\bigr]$。

于是

$$
\operatorname{Var}(Z)=p(1-p)\bigl[(1-b)^2(1-p)+b^2p-p(1-p)\bigr].
$$

把方括号展开：

$$
(1-p)-2b(1-p)+b^2(1-p)+b^2p-p+p^2=(1-p)^2-2b(1-p)+b^2=(1-p-b)^2 ,
$$

所以

$$
\boxed{\operatorname{Var}=\frac{p(1-p)\,(1-p-b)^2}{n}} .
$$

取 $b=0$ 就回到 (a) 的结果。

**讨论**：
- 方差是 $b$ 的二次函数，在 $b^\star=1-p$ 处为零。此时两种动作给出相同的 $Z=p(1-p)$，估计量变成常数。
- 最优基线是 $1-p$，而不是平均奖励 $p$。原因是两个动作的得分函数大小不同（$1-p$ 和 $p$），方差最小的基线是按 $(\nabla\log\pi)^2$ 加权的平均奖励，$b^\star=\mathbb E[r\,(\nabla\log\pi)^2]/\mathbb E[(\nabla\log\pi)^2]$。
- 基线离 $1-p$ 越远，方差越大。如果 $|1-p-b|>1-p$，方差甚至比不用基线还大。

**(c)** 代入 $b=p$：

$$
\operatorname{Var}_{b=p}=\frac{p(1-p)(1-2p)^2}{n},
\qquad
\frac{\operatorname{Var}_{b=p}}{\operatorname{Var}_{b=0}}=\frac{(1-2p)^2}{(1-p)^2}.
$$

两个方差谁大谁小，**取决于 $p$**：

- $(1-2p)^2<(1-p)^2 \iff |1-2p|<1-p$。对 $p\in(0,1)$，$1-2p<1-p$ 总是成立，所以条件等价于 $2p-1<1-p$，也就是 $p<2/3$。
- 当 $p<2/3$ 时，均值基线**降低**方差。$p=1/2$ 时方差为 0，因为 $b=p=1-p$ 恰好就是最优基线。
- 当 $p=2/3$ 时两者相等；当 $p>2/3$ 时，均值基线**增大**方差。$p\to1$ 时比值趋于 $\infty$。

直观解释：$p$ 很大时，几乎总是采到 $A=1$，而这个动作的得分 $1-p$ 很小。减去 $b=p$ 之后，罕见的 $A=0$ 样本带上了大小约为 $p^2$ 的权重，方差主要来自这部分。

## Problem (grpo_experiments_standard_on_policy)：GRPO 提升 OLMo-2-0425-1B 在 GSM8K 上的表现

### (a) 训练脚本

- **`scripts/grpo.py`**：完整的 GRPO 训练循环。
  - 参数：模型名、提示、训练集和验证集路径、采样超参数、训练超参数、seed、续跑等。
  - 启动时依次初始化 vLLM、W&B、数据集、模型和 AdamW。
  - 每个 rollout step 的流程：
    1. 把策略权重同步到 vLLM；
    2. 每 10 步在 1024 道验证题上评测，采样参数与训练相同，seed 固定为 0；
    3. 对 32 道训练题各采样 8 个回答；
    4. 用 `grpo_train_step_from_tensors` 做一次 GRPO 更新：组内均值和标准差归一化优势，序列长度归一化，梯度裁剪到 1.0；
    5. 写日志。每 40 步把训练 rollout 记录到 W&B 表格和 jsonl。
  - 训练直接使用 vLLM 返回的 prompt 和 response token id，避免重新分词带来的不一致。断点每 50 步保存一次，可以续跑。
- **启动入口**：
  - `scripts/modal_grpo.py`：双卡 Modal 入口。一张卡跑 vLLM 服务，另一张卡训练，权重通过 NCCL 同步。
  - `scripts/grpo_colab.py` 和 `cs336_alignment/vllm_colocated.py`：单卡入口。vLLM 与训练在同一个进程、同一张卡上分时运行，权重在进程内直接拷贝；训练时 vLLM 进入休眠，释放显存。
  - 两个入口运行的是同一个 `train()`。

**超参数**：与讲义推荐值相同。
- $n_\text{train}=6400$，$n_\text{val}=1024$，200 个 rollout step，lr $=10^{-5}$；
- rollout 批大小 = 训练批大小 = 256（32 道题 × 8 个回答）；
- temperature 1.0，max_tokens 512，stop 串 `</answer>`；
- max_grad_norm 1.0，AdamW 的 betas 为 (0.9, 0.95)，weight_decay 为 0。

为了节省显存，microbatch 没有用讲义的 8 条（梯度累积 32 步）：seed 0、1 用 4 条（累积 64 步），seed 2、3 用 16 条（累积 16 步）。损失按 $n_\text{mb}/B$ 缩放，所以三种切法得到的梯度在数学上相同。我用一个朴素参考实现验证过：累积步数取 1/2/3/5/16 时，loss 和梯度一致，参数差 $\le1.2\times10^{-7}$。

### (b) 脚本正确的证据

**50 步试跑**（seed 0，Modal 双 L40S）：
- 验证准确率在第 0/10/20/30/40/50 步分别是 0.1% → 1.9% → 3.4% → 5.2% → 5.2% → 3.2%。
- 第 40 步的训练 rollout 中，256 个回答里有 12 个答对，典型写法是 `" 50 </think> <answer> 50</answer>"`。此时模型学会的是"短答案 + 正确格式"。
- 第 40–50 步回答开始变长，格式正确率暂时下降。完整的 200 步运行表明，这是向长链式推理转变的开端，不是训练失稳。

**其他检查**：
- 从第 20 步的断点远程续跑，训练能正常接着进行，指标衔接无误。
- 第 0 步做了 token 审计：vLLM 返回的 token 解码后与文本一致，答案标签的位置也匹配，两项不一致比例都是 0。
- 在 1–2 步的小实验中，梯度范数为 0.5–1.3，参数确实发生了变化。
- 下面 (c) 中 4 个 seed 的验证准确率都从 0.1% 升到 45–52%，这是最直接的证据。

### (c) 4 个 seed 的结果

最终验证准确率（第 200 步，1024 题）：

| seed | 运行环境 | 最终准确率 | 峰值 | 准确率首次 ≥25% 的步数 | 最终验证平均长度 |
|---|---|---|---|---|---|
| 0 | Modal 双 L40S | 46.68% | 47.56%（第 180 步） | 50 | 135 |
| 1 | A800 单卡 | 47.75% | 47.75%（第 200 步） | 70 | 145 |
| 2 | A800 单卡 | 52.05% | 52.25%（第 190 步） | 30 | 188 |
| 3 | A800 单卡 | 45.31% | 45.31%（第 200 步） | 90 | 143 |
| **均值 ± 标准差** | | **47.95% ± 2.91** | | | |

**4 个 seed 的平均最终验证准确率为 47.95%，满足 ≥25% 的要求。**

![验证集指标](figures/grpo_std200_validation.png)

![训练指标](figures/grpo_std200_training.png)

图中细线是各个 seed，粗黑线是 4 个 seed 的均值，灰色带是逐步的最小值到最大值。训练指标用了 5 步滑动平均。loss 和梯度范数只统计实际执行了更新的步：如果整批的优势全为 0，这一步不更新，对应的值记为缺失。

**分析**：

- **训练分三个阶段，各 seed 的差异主要在起飞时间**：
  1. **冷启动**：初始准确率约 0.1%，大多数组 8 个回答全错，组内标准差为 0，优势也为 0。所以开始时"组内标准差为 0 的比例"接近 1，很多步根本不更新。seed 1 前 30 步只更新了 1 次，200 步里共跳过 39 步；seed 3 只跳过 3 步。
  2. **起飞**：一旦有足够多带非零优势的组，格式奖励会先于准确率上升，在第 10–70 步之间升到 90% 以上。seed 0、1、3 还会先把回答缩短到 20–55 token，也就是只写一个算式就给答案。之后回答重新变长，出现逐步推理，准确率随之快速上升。seed 2 没有经过缩短阶段，直接在长回答上学会，第 30 步就达到 27%。
  3. **平台期**：大约 100 步以后，各 seed 的准确率缓慢升到 45–52%，格式正确率稳定在 95% 以上。
- **运行间的波动**：同一步上，不同 seed 的验证准确率可以相差 30–40 个百分点。例如第 50 步时，最低的 seed 1 只有 1.9%，最高的 seed 2 有 41.3%。但到了第 200 步，差距缩小到 45–52%，标准差 2.9 个百分点。所以单个 seed 的中途曲线很不可靠，比较方法时应该看多个 seed 的终点，或者看曲线下面积。
- **熵和多样性**：
  - token 熵从约 1.0 降到约 0.15，各 seed 几乎一致，策略明显变得确定。
  - 最后 10 步的 pass@8 约为 0.76–0.84，pass@1 只有 0.46–0.57，说明组内仍有不少多样性。
  - 组内标准差为 0 的组稳定在约 40%。这些组要么全对，要么全错，对梯度没有贡献，相当于每批有效样本只有约 60%。
- **梯度和损失**：
  - 梯度范数的中位数在 0.56–0.88 之间，基本低于裁剪阈值 1.0。偶有尖峰，例如 seed 1 第 199 步达到 2.47，会被裁剪到 1.0。
  - seed 2 的梯度范数一直最低（约 0.55），它的回答也最长（约 175–190 token）。这与序列长度归一化一致：每个 token 的权重是 1/len，回答越长，梯度越小。
  - loss 是带优势权重的平均 log-prob 的相反数，数值在 −0.01 附近，本身没有明确的物理意义。它是负数，因为优势为正的回答平均 log-prob 更高。
- **截断**：训练回答被 512 token 截断的比例始终在 1–3%，验证集最终也只有 1–3%。回答变长没有失控。

### 训练前后的回答示例（seed 2，验证集，同一题）

**例 1**（标准答案 540）：*James decides to run 3 sprints 3 times a week. He runs 60 meters each sprint. How many total meters does he run a week?*

- 训练前（第 0 步，错误）：
  > It would equate to 6 sprints * 60m per sprint * 3 sessions * 3 weeks = 810 meters of total distance. </answer>

  没有推理过程，算式本身也错了，而且缺少 `</think>` 和 `<answer>` 标签。
- 训练后（第 200 步，正确）：
  > Let's break it down step by step. James runs 60 meters in each sprint. If he runs 3 sprints 3 times a week, … 60 meters/sprint * 3 sprints = 180 meters. … the total distance he runs in a week is 180 meters * 3 weeks = 540 meters. … </think> <answer> 540 </answer>

  这是训练后典型的回答方式：以 "Let's break it down step by step" 开头，逐步计算，最后在 `<answer>` 里只写一个数字。其中有一句措辞不通（"3 weeks a week"），但计算是对的。

**例 2**（标准答案 18）：鸭子每天下 16 个蛋，早餐吃 3 个，烤松饼用 4 个，剩下的每个卖 2 美元。

- 训练前：只减去了早餐的 3 个，得到 `$26`，而且整句写在 `<answer>` 里，格式不合规。
- 训练后（仍然错误）：
  > … She also bakes muffins for her friends using 4 eggs each day, which is 4 * 2 = 8 eggs. … 16 - 11 = 5 eggs … 5 * 2 = $10 … </think> <answer> 10 </answer>

  格式和推理结构都对了，但把"用 4 个蛋"误读成了 4×2。这是训练后剩余错误的典型情况：读错题意，或者中间算错。

**例 3**（Carla 下载 200 GB 文件，标准答案 160）：
- 训练前：输出了一长串无关文本（`Cloud Storage</think> … <pagination="true"> 1-536.5/Hexomino …`），被截断。
- 训练后：开始逐步分析题目，但推理过程太长，在 512 token 处被截断，没有给出答案。

**结论**：训练明显改善了回答。模型从"格式随机、经常不在答题"，变成了"稳定的逐步推理 + 规范的 `<answer>` 数字"。剩下的错误主要是题意理解和多步计算错误，少数是推理过长被截断。

## Problem (grpo_learning_rate)：学习率扫描

**设置**：以推荐值 $10^{-5}$ 为中心，各取一个更小和更大的学习率：$3\times10^{-6}$ 和 $3\times10^{-5}$，相当于在对数尺度上各偏离约半个数量级。其余超参数与 §4.3 完全相同（r1_zero 提示，200 个 rollout step，每步 32 道题 × 8 个回答）。

**种子数**：§4.3 中 4 个 seed 的最终准确率标准差约 2.9 个百分点，但中途差异可达 30–40 个百分点。受算力限制，新的两个学习率各跑 2 个 seed（seed 0、1），$10^{-5}$ 直接用 §4.3 的 4 个 seed。从结果看，2 个 seed 足以判断"太小"和"太大"两个方向，但不足以精确估计均值。这一点下面的分析会提到。

**结果**（第 200 步的验证准确率，1024 题；后三列是最后 10 个训练步的平均值）：

| 学习率 | seed | 最终准确率 | 峰值（步） | 最终格式正确率 | 最终验证平均长度 | 实际更新步数 / 200 | token 熵 | 组内标准差为 0 的比例 | pass@8 |
|---|---|---|---|---|---|---|---|---|---|
| $3\times10^{-6}$ | 0 | 9.96% | 9.96%（200） | 78.9% | 94 | 124 | 0.83 | 0.61 | 0.39 |
| $3\times10^{-6}$ | 1 | 5.66% | 5.66%（200） | 74.2% | 90 | 88 | 0.94 | 0.75 | 0.25 |
| $10^{-5}$ | 0–3 | 45.31%–52.05% | 45.31%–52.25% | 94.9%–97.6% | 135–188 | 161–197 | 0.13–0.17 | 0.38–0.49 | 0.76–0.84 |
| $3\times10^{-5}$ | 0 | **5.47%** | 8.50%（140） | 99.8% | 34 | 159 | 0.08 | 0.85 | 0.15 |
| $3\times10^{-5}$ | 1 | 47.17% | 51.46%（180） | 97.2% | 175 | 175 | 0.14 | 0.49 | 0.78 |

各学习率的平均最终准确率：$3\times10^{-6}$ 为 **7.8%**（2 个 seed），$10^{-5}$ 为 **47.9%**（4 个 seed），$3\times10^{-5}$ 为 **26.3%**（2 个 seed，两个值相差很大）。

![学习率扫描](figures/grpo_lr_sweep.png)

左图：横轴是学习率（对数刻度），每个点是一个 seed 的最终验证准确率，黑线连接各学习率的均值。右图：每个 seed 的验证准确率曲线，颜色表示学习率。

**分析**：

- **$10^{-5}$ 最好，也最稳定。** 4 个 seed 都在 45–52%。在测试的三个取值里，推荐值是最优的，所以后续实验继续使用 $10^{-5}$。
- **$3\times10^{-6}$：太小，200 步内没学完，但没有发散。**
  - 两个 seed 在前 100 步验证准确率几乎不动，一直是 0.1–0.3%。前 50 步 seed 0 只更新了 13 次，而 $10^{-5}$ 的 seed 0 同期更新了 46 次。
  - 原因是冷启动的正反馈太弱：每次更新的步长只有 $10^{-5}$ 的三分之一，答对的概率几乎没有提升，后面的步骤仍然很难采到正确回答，所以大量步骤因为整批优势为 0 而跳过。
  - 两个 seed 到第 140 步左右才开始上升。第 200 步时仍在明显上升（seed 0 在第 180/190/200 步分别是 5.1%/6.3%/10.0%），回答长度约 90 token，还没有出现 $10^{-5}$ 那种"回答变长、准确率跳升"的转折。所以 7.8% 是训练步数不够的结果，不是这个学习率的上限。
- **$3\times10^{-5}$：不稳定，有一个 seed 发散后没能恢复。**
  - **seed 0 发散了。** 第 0–13 步训练格式正确率在 20% 和 100% 之间剧烈摆动，token 熵也在 0.2 和 1.3 之间跳动。第 13 步的一次更新之后，模型不再输出 `</think> <answer>`，而是开始编造下一轮对话（例如 "User: … Assistant: …"），回答长度涨到 200–320 token，截断比例升到 15–28%。
  - 第 14–36 步，256 个回答全部答错，组内优势全为 0，**一次更新都没有**。模型坏了就采不到正确回答，采不到正确回答就没有梯度去修复，这是 on-policy RL 特有的死锁。
  - 第 37 步之后，偶尔出现的正确回答让它慢慢恢复：第 70 步格式正确率回到 100%。但它停在"只写一个算式、约 34 token"的短答案模式，准确率在 5–8% 之间，直到第 200 步也没有转向长推理。
  - 卡住的原因是熵崩塌。最后 10 步 token 熵只有 0.08，85% 的组 8 个回答完全相同，pass@8 只有 0.15。组内没有差异就没有对比信号，模型也就没有机会探索出更长的推理。
  - **seed 1 没有发散。** 第 20 步格式正确率也一度掉到 23%，但很快恢复，第 50–60 步完成了从短答案到长推理的转折，最终 47.17%，峰值 51.46%，与 $10^{-5}$ 相当。
- **学习率越大，seed 之间的方差越大。** 在 $10^{-5}$ 下，seed 间的最终准确率差距约 7 个百分点；在 $3\times10^{-5}$ 下，差距约 42 个百分点。原因有两点：
  - AdamW 会按梯度的历史尺度做归一化，每步的参数改动量大致与学习率成正比，和梯度准不准关系不大。
  - 冷启动时梯度只由少数几个答对的样本决定，噪声很大。学习率越大，一个噪声批次就越可能把策略推到坏的区域，而 on-policy 的反馈环会把这种偏离放大。
  
  所以 $3\times10^{-5}$ 的问题不在于必然发散，而在于发散风险高、结果高度依赖运气。只看一个 seed 会得出完全相反的结论（"一定发散"或"与 $10^{-5}$ 相当"）。要更准确地估计 $3\times10^{-5}$ 的发散概率，需要更多 seed。
- **可信度**：$3\times10^{-6}$ 明显更差这一结论比较可靠，两个 seed 方向一致，而且到第 200 步都远低于 $10^{-5}$ 的任何一个 seed。$3\times10^{-5}$ 的均值 26.3% 只来自 2 个相差悬殊的 seed，不确定性很大，只能说它"平均不如 $10^{-5}$，且风险更高"。

**原始数据**：`outputs/lr_sweep/lr{3e-6,3e-5}-seed{0,1}/`（metrics、验证回答、日志；W&B 离线记录在 `outputs/lr_sweep/wandb/`）。作图脚本：`scripts/plot_lr_sweep.py`，运行方式：`uv run --no-project --with matplotlib --with numpy python scripts/plot_lr_sweep.py . Note/figures`。所有运行都在 A800 单卡上完成，与 §4.3 的 seed 1–3 用同一套代码和环境。

---

# §5 强化学习算法变体（书面题）

## Problem (think_about_length_normalization)

**按序列长度归一化**（GRPO）：每条回答先在自己的 token 上取平均，所以每条回答对梯度的总贡献一样大。

- **优点**：
  - 梯度大小不随回答长度变化，训练比较稳定；
  - 少数特别长的回答（例如循环输出、被截断的回答）不会主导整批梯度。
- **缺点**：
  - 估计量有偏：长回答里每个 token 的权重是 $1/\text{len}$，比短回答里的 token 小。
  - 对正优势，会偏向更短的正确回答。
  - 对负优势，长的错误回答每个 token 受到的惩罚更轻。也就是说，"错的时候写长一点"代价更小，这正是 Dr. GRPO 指出的长度偏差：错误回答越写越长。

**用常数 $Z$ 归一化**（Dr. GRPO）：每个 token 的权重相同。

- **优点**：在使用均值基线时，它就是期望奖励梯度的无偏估计（差一个常数倍），不会引入长度偏差。
- **缺点**：
  - 长回答在梯度里占的比例更大；
  - 整批梯度的大小会随平均长度变化，相当于有效学习率随回答长度漂移；
  - 被截断或循环的长回答会带来很大的梯度分量，方差更高。

**适用场景**：
- 如果回答长度变化很大，而且任务确实需要长推理（例如长链式数学推理），常数归一化更合适，因为它不会系统性地鼓励写长的错误回答。
- 如果错误回答大多是很长的循环或截断，序列归一化会稀释对它们的惩罚，更容易出现长度暴涨。
- 如果回答长度大致相同，两者几乎没有区别。
- 如果更关心稳定性（例如学习率较大，或奖励很嘈杂），序列归一化把每条回答的梯度限制在有界范围内，更保险。

## Problem (think_about_rft)

**期望**：奖励是二值的，所以 $\mathbf 1\{r=1\}=r$，RFT 的梯度可以写成

$$
\frac1Z\sum_x\sum_j r(y^{(j)}\mid x)\nabla_\theta\log\pi_\theta(y^{(j)}\mid x).
$$

这其实就是不带基线的 REINFORCE。它的期望是 $\frac GZ\nabla_\theta\mathbb E_x\mathbb E_y[r]$，也就是期望奖励梯度的常数倍，所以 RFT 确实是策略梯度。

Dr. GRPO 用组均值作基线。由讲义中的式 (21)–(24)，它的期望是 $\frac{G-1}{G}\cdot\frac GZ\nabla_\theta J_\theta$。

所以两者的**期望方向相同，只差一个常数因子 $(G-1)/G$**，可以被学习率吸收。

**方差**：一般预计 Dr. GRPO 更低。
- RFT 不减基线。当一个题的组内全部答对时，RFT 仍然给每条回答 $+1$ 的权重，产生一个大而无用的梯度：它只是进一步提高已经很可能出现的回答的概率，让熵下降。Dr. GRPO 在这种组上的梯度恰好为 0。
- RFT 从不惩罚错误回答，只靠提高正确回答的概率、间接降低其他回答的概率。
- 不过，由 `baseline_calcs` 可知，均值基线并非总能降低方差：对于通过率很高的题，均值基线可能让方差更大。所以"Dr. GRPO 方差更低"是典型情况，不是定理。

**更适合用哪个**：
- **偏向 RFT**：
  - 负样本不可靠时，例如验证器有假阴性；
  - 想要训练稳定、接近监督学习时；
  - 想复用 SFT 的基础设施时；
  - 奖励很稀疏时：只要组里有一个答对，RFT 就有信号，而且跳过错误样本后计算量很小。
- **偏向 Dr. GRPO**：
  - 需要主动压低某些错误行为时，例如格式错误、无限循环；
  - 想避免在已经学会的题上继续压低熵、过早收敛时；
  - 想要方差更低的更新时。

## Problem (derive_difficulty_reweightings)

记 $\eta(x)=\mathbb E_{y\sim\pi_\theta}r(y\mid x)$。奖励是二值的，所以 $\operatorname{Var}_y[r]=\eta(1-\eta)$。

当 $Z=G$、$G\to\infty$ 时，组均值 $\mu\to\eta(x)$，样本平均趋于期望。再利用基线不改变期望（式 17），得到

$$
\frac1G\sum_{j=1}^G(r_j-\mu)\nabla_\theta\log\pi_\theta(y^{(j)})
\;\longrightarrow\;
\mathbb E_y\bigl[(r-\eta)\nabla_\theta\log\pi_\theta(y)\bigr]
=\nabla_\theta\eta(x).
$$

如果优势还要除以一个只依赖于 $x$ 和当前策略的量 $c(x)$（$G\to\infty$ 时它收敛到常数），估计量就趋于 $\nabla_\theta\eta(x)/c(x)$。这正是 $J_{\theta,w}$ 取 $w=1/c$（并对 $w$ 停止梯度）时的梯度。

**(a) Dr. GRPO**：$c=1$，所以

$$
\boxed{w(x)=1}.
$$

它优化的就是原始目标 $J_\theta=\mathbb E_x[\eta(x)]$，对所有题一视同仁。不过，梯度 $\nabla\eta$ 本身在 $\eta$ 接近 0 或 1 时很小，所以很难的题和已经学会的题对更新的贡献天然就小。

**(b) GRPO（除以标准差）**：组内标准差趋于 $\sqrt{\eta(1-\eta)}$。`torch.std` 的无偏校正因子 $\sqrt{G/(G-1)}\to1$，不影响极限。所以

$$
\boxed{w(x)=\frac1{\sqrt{\eta(x)\,(1-\eta(x))}}}.
$$

这个权重在 $\eta=1/2$ 时最小，越靠近 0（很难）或 1（几乎已经会了）越大。也就是说，GRPO 同时放大很难和很容易的题。$\eta\in\{0,1\}$ 时它没有定义，但这时 $\nabla\eta$ 的样本估计为 0，实现中靠 `advantage_eps` 保护除法。

**(c) MaxRL（除以均值）**：$c\to\eta(x)$，所以

$$
\boxed{w(x)=\frac1{\eta(x)}}.
$$

对应的梯度是 $\mathbb E_x[\nabla_\theta\eta/\eta]=\nabla_\theta\mathbb E_x[\log\eta(x)]$。也就是说，MaxRL 最大化的是"答对概率的对数似然"，这也是它名字的由来。难题（$\eta$ 小）的权重大，已经学会的题权重趋于 1。

## Problem (think_about_advantage_normalization)

以 $G=8$、一组只有 1 个回答答对（$\mu=1/8$）为例，三种做法给出的优势如下（标准差用 `torch.std` 的无偏版本，$\approx0.354$）：

| 做法 | 答对那条的优势 | 答错各条的优势 |
|---|---|---|
| 不归一化（Dr. GRPO） | $0.875$ | $-0.125$ |
| 除以标准差（GRPO） | $\approx2.47$ | $\approx-0.35$ |
| 除以均值（MaxRL） | $7$ | $-1$ |

- **除以标准差（GRPO）**：
  - 优点：每组优势的尺度统一，不受奖励尺度影响，各组的梯度范数大致相当，训练稳定。冷启动时，一组里唯一答对的回答会被放大，比不归一化学得快。
  - 缺点：期望有偏，而且同时放大很难和很容易的题。比如 7/8 答对的组，那条错误回答会得到很大的负优势；如果它其实是被验证器误判的，就会放大噪声。
- **除以均值（MaxRL）**：
  - 优点：集中火力攻克难题，对应最大化 $\log$ 通过率。当数据集里有大量低通过率的题时，它最有效。
  - 缺点：$\mu$ 很小时权重极大（1/8 时为 7），方差高，对偶然答对（例如蒙对）的样本很敏感；只适用于非负奖励，奖励可能为 0 均值或为负时不好定义；几乎已经会的题权重很小。
- **不归一化（Dr. GRPO）**：
  - 优点：就是期望准确率的无偏梯度（差常数倍），最"诚实"。
  - 缺点：梯度大小随 $\eta(1-\eta)$ 变化，难题和易题的信号都弱。冷启动时进展最慢：上表中答对样本的优势只有 0.875。

**联系本次实验**：我们的 4 个 seed 都从约 0.1% 的准确率开始，冷启动阶段长短不一（第 30–90 步才超过 25%）。在这种"几乎所有题都很难"的阶段，可以预期 MaxRL 和 GRPO 起步比 Dr. GRPO 快，Dr. GRPO 可能更慢。反过来，如果大部分题已经接近学会，而验证器可能有噪声，不归一化或标准差归一化会更稳。如果奖励是连续值或尺度未知，标准差归一化最方便。

---

# §6 异策略强化学习（书面题）

## Problem (derive_surrogate_objectives)

设回答长度都等于偶数 $L$。仿照词元级的推导，定义第 $t$ 个"成对代理策略"：第 $2t-1$ 和第 $2t$ 个位置从 $\pi_\theta$ 采样，其余位置都从 $\pi_0$ 采样，即

$$
\tilde\pi_t(y\mid x)=
\Bigl(\prod_{s\le 2t-2}\pi_0(y_s\mid x,y_{<s})\Bigr)\,
\pi_\theta(y_{2t-1}\mid x,y_{<2t-1})\,\pi_\theta(y_{2t}\mid x,y_{<2t})\,
\Bigl(\prod_{s\ge 2t+1}\pi_0(y_s\mid x,y_{<s})\Bigr).
$$

**代理目标**：

$$
\boxed{J_\theta^{\mathrm{pair}}=\mathbb E_x\Bigl[\sum_{t=1}^{L/2}\mathbb E_{y\sim\tilde\pi_t(\cdot\mid x)}\bigl[r(y\mid x)\bigr]\Bigr]} .
$$

**推导**：$\tilde\pi_t$ 与 $\pi_0$ 只在第 $2t-1$、$2t$ 两个因子上不同，所以

$$
\frac{\tilde\pi_t(y\mid x)}{\pi_0(y\mid x)}=
\frac{\pi_\theta(y_{2t-1}\mid x,y_{<2t-1})\,\pi_\theta(y_{2t}\mid x,y_{<2t})}
{\pi_0(y_{2t-1}\mid x,y_{<2t-1})\,\pi_0(y_{2t}\mid x,y_{<2t})}
\;\equiv\;\rho_t .
$$

做重要性重加权，从 $\pi_0$ 采样：

$$
J_\theta^{\mathrm{pair}}=\mathbb E_x\Bigl[\sum_{t=1}^{L/2}\mathbb E_{y\sim\pi_0}\bigl[\rho_t\,r(y\mid x)\bigr]\Bigr].
$$

$\pi_0$ 和 $r$ 都与 $\theta$ 无关，梯度只作用在 $\rho_t$ 上。由对数导数技巧，$\nabla_\theta\rho_t=\rho_t\nabla_\theta\log\rho_t=\rho_t\nabla_\theta\log\bigl(\pi_\theta(y_{2t-1}\mid\cdot)\pi_\theta(y_{2t}\mid\cdot)\bigr)$，于是

$$
\nabla_\theta J_\theta^{\mathrm{pair}}
=\mathbb E_x\mathbb E_{y\sim\pi_0}\Bigl[\sum_{t=1}^{L/2}\rho_t\,r(y\mid x)\,
\nabla_\theta\log\bigl(\pi_\theta(y_{2t-1}\mid x,y_{<2t-1})\pi_\theta(y_{2t}\mid x,y_{<2t})\bigr)\Bigr].
$$

这正是题中估计量的期望，所以它优化的就是 $J_\theta^{\mathrm{pair}}$：在"每次只让相邻两个位置由当前策略生成"的 $L/2$ 个代理策略下，期望奖励之和。

和词元级的情况一样，它在前缀 $y_{<2t-1}$ 和后缀 $y_{>2t}$ 上仍然沿用旧策略 $\pi_0$，所以有偏。重要性比值是两项的乘积，方差介于词元级和序列级之间。

## Problem (think_about_importance_reweighting)

1. **(a) 不做重要性重加权**：
   - 方差最低，没有引入任何额外方差；
   - 偏差最大，而且偏差随 $\pi_\theta$ 偏离 $\pi_0$ 的程度增长，没有任何机制限制这种偏离。
   - 适用场景：每个推理批次只做很少几次更新（例如 2 个小批次），或学习率很小，策略几乎没动。这时偏差可以忽略，又省去计算 old log-prob 的成本。
2. **(b) PPO/GRPO 风格，词元级重加权 + 裁剪**：
   - 每个 token 的比值都接近 1，不会像序列级比值那样随长度指数放大，方差低；
   - 偏差来源有两个：前缀和后缀仍然来自 $\pi_0$（见代理目标），以及裁剪本身；
   - 裁剪相当于信任域：某个 token 一旦偏离 $1\pm\varepsilon$，就不再沿有利方向更新。
   - 适用场景：中等程度的异策略，例如每批做 2–8 次更新，是稳妥的默认选择。
3. **(c) GSPO 风格，序列级几何平均 + 裁剪**：
   - 权重与序列级奖励在同一层级上，整条回答作为一个单位被保留或裁掉，对前缀和后缀的处理更一致；
   - 取 $1/L$ 次方后，权重不会随长度指数爆炸，方差远低于原始的序列级比值；
   - 几何平均不等于真正的序列比值，裁剪也会带来偏差，所以仍然有偏；
   - 一条序列里个别 token 比值异常，只会温和地影响整条序列的权重，不会像词元级那样逐个被裁剪。
   - 适用场景：回答很长、token 级比值很嘈杂的情况，例如 MoE 模型的路由会抖动，或者推理引擎与训练框架的数值不一致。另外，当奖励本身是序列级的，希望整条回答一起被接受或拒绝时，它也更合适。

**总结**：
- 偏差方面，大致是 (a) 最大；(b) 和 (c) 都靠裁剪把偏差控制在信任域内，偏差来源不同。
- 方差方面，(a) 最低，(b) 和 (c) 都很低。真正方差高的是不裁剪的序列级乘积比值，(b) 和 (c) 都避开了它。
- 越是偏离同策略（每批更新次数越多），越需要 (b) 或 (c)。回答越长、token 级噪声越大，越倾向于 (c)。

---

# 待完成（尚未运行的实验）

以下题目需要新的训练运行，目前**没有数据，不写结论**：

- `grpo_prompt_ablation`：用 `question_only` 和 `r1_zero_three_shot` 两种提示，各跑几个 seed。
- 5.x 的实现题（Dr. GRPO 和 MaxRL 的组内归一化、常数损失汇总、各变体的训练步骤）和 `grpo_experiments_variants_on_policy`。
- 6.x 的实现题（异策略损失 noclip/grpo/gspo、异策略训练步骤）和 `grpo_experiments_off_policy`。

**数据位置**：
- 本节结果对应的原始数据：seed 0 在 `outputs/grpo_modal_seed0/`，seed 1–3 在 `outputs/grpo_a800/`，50 步试跑在 `outputs/grpo_modal_check50/`。
- 作图脚本：`scripts/plot_std200.py`，运行方式：`uv run --no-project --with matplotlib --with numpy python scripts/plot_std200.py . Note/figures`。
