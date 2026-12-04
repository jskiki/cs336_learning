# CS336 第 5 次作业（对齐）· 用强化学习提升推理能力

版本 26.0.0  
CS336 课程组  
2026 年春季

## 1 作业概览

本次作业将带你实际训练一个语言模型，使其能够推理并解决下游任务。

**你将实现的内容**

1. 零样本、少样本和思维链提示。
2. 组相对策略优化（Group Relative Policy Optimization，GRPO），一种根据外部奖励提升模型表现的强化学习算法。
3. 多种策略梯度估计方法，用于探索方差缩减和重要性权重裁剪策略。

**你将运行的实验**

1. 测量 OLMo-2-0425-1B 在 GSM8K 上使用不同提示的表现。
2. 在 OLMo-2-0425-1B 上运行同策略 GRPO，提升其在 GSM8K 上的表现。
3. 运行 RFT、Dr. GRPO 和 MaxRL 等强化学习变体，探索强化学习中的算法选择。
4. 运行异策略 GRPO，以加快训练并探索不同的裁剪策略。

**代码结构**

作业代码和这份说明都在 [GitHub 仓库](https://github.com/stanford-cs336/assignment5-alignment)中。请用 `git clone` 克隆仓库。如果有更新，课程组会通知你，可以用 `git pull` 拉取最新版本。

1. `cs336_alignment/*` 是你编写第 5 次作业代码的地方。除了下文介绍的起始代码，这里基本是空的，你可以从头实现。
2. `cs336_alignment/vllm_utils.py` 包含启动 vLLM 服务器、生成回复和同步权重的代码。
3. `cs336_alignment/drgrpo_grader.py` 包含给数学题模型输出评分的代码。
4. `cs336_alignment/prompts/*` 中有课程组提供的提示文本文件。
5. `tests/*.py` 所在目录包含必做的 GRPO 测试和选做的对齐／安全补充作业测试。`tests/test_grpo.py` 中的必做测试调用 `tests/adapters.py` 中定义的接口。你需要实现适配器，将自己的代码接入测试。添加测试或修改测试代码可能有助于调试，但你的实现应通过原样提供的测试套件。
6. `README.md` 包含环境搭建的基本指引。

**提交方式**

在 Gradescope 提交以下文件。

- `writeup.pdf`：回答全部书面问题，并对答案进行排版。
- `code.zip`：包含你编写的全部代码。运行 `test_and_make_submission.sh` 中的脚本来创建该文件。

## 2 引言

### 2.1 背景

在前四次作业中，我们学习了如何预训练基础模型。接下来学习后训练。有了基础模型之后，怎样把它变成能解决下游任务的实用工具？

对齐是后训练的一部分。预训练使用的数据配比和训练目标，使模型获得广泛的知识和行为。但当我们请模型完成任务时，希望它表现为一名有帮助且无害的助手。将用途广泛的基础模型变成专门的对话模型，这一过程称为“指令微调”或“对齐”。选做的第 5 次作业补充材料将介绍这些技术。

强化学习是后训练的另一个组成部分。预训练旨在让模型掌握广泛的知识，因此我们使用覆盖面很广的数据，例如网页文本。后训练中的强化学习则聚焦于具体任务，目标是让模型在该任务上取得很高的准确率，例如解决数学题。这个更窄的目标与预训练至少有两点不同。（a）可用数据少了。（b）训练目标从追求“覆盖面”，即掌握广泛的知识，变成追求“精确性”，即给出准确的回复。为此，我们需要一种新的技术，即强化学习（RL）。

在强化学习中，我们有一组问题和一个评分函数。评分函数判断一条回复是否正确解决了问题。例如，在编程任务中，我们可能有一道题“编写一个反转列表的 Python 函数”，评分函数则由一组测试用例组成，例如 `assert f([0, 1, 2]) == [2, 1, 0]`。在数学任务中，我们可能有一道推理应用题，例如“4 年前汤姆的年龄是约翰的一半，约翰现在 20 岁，汤姆现在几岁？”，评分函数会解析最终答案并检查它是否正确（12 岁）。与预训练不同，强化学习没有可供模仿的回复数据集。编程任务没有提供正确的 Python 解法，数学题也没有提供得出答案的正确推理链。我们直接以模型准确率为目标做梯度更新。概括来说，强化学习会从模型采样回复，用评分函数打分，再提高正确回复的权重。

本次作业将从数学和实验两个角度学习强化学习。强化学习耗时长，而且容易不稳定。做强化学习实验也有难度，因为不同随机种子下的运行结果方差很大，看似微小的实现细节也会产生显著影响。本次作业将介绍大语言模型的强化学习，并探索其中的一些难题。

### 2.2 模型与数据集

本次作业使用基础模型 [OLMo-2-0425-1B](https://huggingface.co/allenai/OLMo-2-0425-1B)。它在 [OLMo-mix-1124](https://huggingface.co/datasets/allenai/olmo-mix-1124) 上进行预训练，再在 [Dolmino-mix-1124](https://huggingface.co/datasets/allenai/dolmino-mix-1124) 上进行中期训练，总计使用了 4 万亿个词元。OLMo-mix-1124 主要由课堂上介绍过的 DCLM-Baseline [J. Li 等，2024] 构成。Dolmino-mix-1124 的数据配比更集中，约 50% 为 DCLM，另约 50% 为指令遵循、数学、代码、STEM 论文和维基百科数据。OLMo-2-0425-1B 的其他细节见 OLMo 2 技术报告 [T. OLMo 等，2024]。学到这里，你应该已经具备理解其中各项设计决策所需的背景。

我们的下游任务使用 GSM8K 数据集 [K. Cobbe 等，2021]。可在作业仓库的 `data/gsm8k/train.jsonl` 和 `data/gsm8k/test.jsonl` 中找到，也可[在线获取](https://huggingface.co/datasets/openai/gsm8k)。数据集包含一批相对简单的小学数学推理应用题，例如下面这一条（文字为译文，保留数据格式）。

```json
{
  "question": "娜塔莉娅四月把夹子卖给了 48 位朋友，五月卖出的数量是四月的一半。她四月和五月一共卖出了多少个夹子？",
  "answer": "娜塔莉娅五月卖出了 48/2 = <<48/2=24>>24 个夹子。\n娜塔莉娅四月和五月一共卖出了 48+24 = <<48+24=72>>72 个夹子。\n#### 72"
}
```

在强化学习过程中，模型将学会为此类题目生成推理过程，从而提高解数学题的能力。

受资源限制，本次作业仅选用一个小规模的模型和数据集组合作为强化学习试验平台。我们选择的小模型训练时用过非常多的词元，数量达到参数量的 4,000 倍，因此能力相当不错，可以在真实数据集上以较小规模观察到有意义的强化学习效果。课堂上训练的模型能力还不足以解数学题。如果做完作业后感兴趣，也可以拿自己在课上训练的模型，在一个更简单的任务上做强化学习。强化学习的训练动态非常依赖模型和数据集，本作业观察到的结果未必能迁移到其他模型与数据集组合。

### 2.3 符号约定

本次作业包含一些数学内容。语言建模和强化学习常用不同的术语指代同一个对象，下面列出后面会用到的符号及两种术语，方便查阅。

| 符号 | 语言建模术语 | 强化学习术语 | 含义 |
| --- | --- | --- | --- |
| $\rho$ | 提示分布或数据集 | 初始状态分布 | 提示或题目的分布。 |
| $x$ | 提示、问题 | 初始状态 | 从 $\rho$ 采样的一条提示或题目。 |
| $y$ | 回复、补全、生成结果、样本 | 采样轨迹（rollout）、轨迹、采样的动作序列 | 对提示 $x$ 采样得到的答案。 |
| $y_t$ | 词元 | 动作 | $y$ 中生成的第 $t$ 个词元。 |
| $y_{<t}$ | 前缀 | | 位置 $t$ 之前生成的所有词元，即 $y_1,\ldots,y_{t-1}$。 |
| $\pi_\theta$ | 模型 | 策略 | 参数为 $\theta$ 的模型，为给定提示 $x$ 的回复 $y$ 赋予概率 $\pi_\theta(y\mid x)$。 |
| $\pi_\theta(y_t\mid x,y_{<t})$ | 下一词元分布 | 时间步 $t$ 的策略 | 给定提示和此前生成的词元时，词元 $y_t$ 的条件概率。 |
| $r(y\mid x)$ | 奖励 | | 表示采样回复正确性的标量分数，本次作业取 0 或 1。 |
| $B$ | 每批提示数 | | 每个推理批次中的提示数。 |
| $G$ | 每条提示的生成数 | 组大小 | 对每条提示采样的回复数量。 |
| $\operatorname{len}(y)$ 或 $L$ | 回复长度 | 时域长度 | 一条回复生成的词元数。 |
| $A^{(i,j)}$ | 优势 | | 扣除基线并归一化后，赋予提示 $i$ 的第 $j$ 条回复的权重。 |

## 3 提示

将预训练基础模型应用于下游任务的第一步是给它提供提示。基础模型在预训练中学到了各种行为，提示能以较低的成本引导模型进入解决任务的模式。后面还会看到，提示的选择也会影响强化学习的训练动态和探索。

最简单的提示方法是给出问题，再从模型的下一词元分布中采样生成答案。我们将这个策略称为 `question_only`，并把它与 `r1_zero` 提示进行比较。后者包含问题，也指示模型进行思维链推理 [DeepSeek-AI 等，2025]。

### 3.1 使用 vLLM 进行推理

要让模型生成回复，需要一个推理引擎。本作业直接使用 vLLM 推理引擎 [W. Kwon 等，2023]。vLLM 实现了多种优化，包括快速 CUDA 内核和高效缓存注意力键值的 PagedAttention。`cs336_alignment/vllm_utils.py` 中提供了启动 vLLM 服务器并生成回复的代码，接口如下。

```python
@dataclass
class VLLMCompletion:
    text: str
    token_ids: list[int]
    finish_reason: str | None

@dataclass
class VLLMServer:
    model_id: str
    gpu: int = 0
    seed: int = 0
    gpu_memory_utilization: float = 0.9

    def start(self) -> None: ...

    def generate_completions(
        self,
        prompts: list[str],
        sampling_params: dict,
        batch_size: int | None = None,
    ) -> list[VLLMCompletion]: ...
```

### 3.2 零样本、少样本和思维链提示

除非另有说明，GSM8K 实验使用下面这个来自 DeepSeek R1-Zero 模型的提示 [DeepSeek-AI 等，2025]。我们将它称为 `r1_zero`。以下是提示的中文译文，实验使用仓库中的英文提示。

```text
用户和助手之间的一段对话。用户提出问题，助手解决问题。助手先在心里进行推理，然后向用户给出答案。推理过程放在 <think> </think> 标签内，答案放在 <answer> </answer> 标签内，即 <think> 在这里写推理过程 </think> <answer> 在这里写答案 </answer>。
User: {question}
Assistant: <think>
```

该提示位于 `cs336_alignment/prompts/r1_zero.prompt`。

提示中的 `question` 指要插入的问题，例如“娜塔莉娅四月把夹子卖给了 48 位朋友，五月卖出的数量是四月的一半。她四月和五月一共卖出了多少个夹子？”我们期待模型扮演助手，从已有的开始标签 `<think>` 后面生成思考过程，用 `</think>` 结束思考，再在答案标签内给出最终的符号形式答案，例如 `<answer> 4x + 10 </answer>`。使用 `<answer> </answer>` 等标签，便于解析模型输出、与标准答案比较，并在看到结束标签 `</answer>` 时停止生成回复。

另一种方法叫少样本提示，即先提供几对问答示例，再给出实际要回答的问题。少样本版本的 `r1_zero` 提示如下（文字为译文）。

```text
用户和助手之间的一段对话。用户提出问题，助手解决问题。助手先在心里进行推理，然后向用户给出答案。推理过程放在 <think> </think> 标签内，答案放在 <answer> </answer> 标签内，即 <think> 在这里写推理过程 </think> <answer> 在这里写答案 </answer>。
User: {question-1}
Assistant: <think> {reasoning-1} </think> <answer> {answer-1} </answer>
User: {question-2}
Assistant: <think> {reasoning-2} </think> <answer> {answer-2} </answer>
User: {question-3}
Assistant: <think> {reasoning-3} </think> <answer> {answer-3} </answer>
User: {question}
Assistant: <think>
```

少样本提示通过提供几个待解任务的示例提升模型表现。开放基础模型公布的基准成绩经常采用少样本设置，例如 OLMo-2-0425-1B 的模型卡中报告的 GSM8K 成绩使用 8 样本提示。课程组在 `cs336_alignment/prompts/r1_zero_three_shot_gsm8k.prompt` 中提供了 3 样本版本的 `r1_zero` 提示，示例取自 [OLMES 仓库](https://github.com/allenai/olmes/blob/main/oe_eval/tasks/fewshot_sources.py#L2247)。

最后，基线还包括 `question_only` 提示，位于 `cs336_alignment/prompts/question_only.prompt`。其含义是“{question} 请将最终答案放在 `\boxed{}` 中”。原模板如下。

```text
{question} Please put your final answer within \\boxed{{}}.
```

虽然提示叫 `question_only`，我们仍要求将最终答案放在方框里，以便下面介绍的评分器解析。

### 3.3 评分函数

模型生成回复后，需要检查答案是否正确。数学题有标准答案，例如 0.5，但模型可以用许多形式给出正确答案，例如 `<answer> 1/2 </answer>` 或“答案是 0.5”。为了正确评定模型输出，需要一个解析函数，接收模型输出和已知标准答案，并返回表示模型答案是否正确的布尔值。

实验将使用近期推理强化学习研究采用的一个快速且较准确的答案解析器 [Z. Liu 等，2025]。`r1_zero` 提示使用 `cs336_alignment.drgrpo_grader.r1_zero_reward_fn` 中的奖励函数。`question_only` 提示没有要求生成 `<think>` 和 `<answer>` 标签，因此用同一评分文件里的 `cs336_alignment.drgrpo_grader.question_only_reward_fn` 评估。后者在 `\boxed{}` 中寻找最终答案。这些奖励函数会返回总奖励、格式奖励和答案奖励。格式奖励和答案奖励分别表示回复是否符合预期格式，以及解析出的答案是否正确。有些研究会对格式正确、答案错误的回复给予部分分数，即非零总奖励。本实验的总奖励直接取答案奖励，格式奖励只用于日志记录。

这些奖励函数的 `ground_truth` 参数只接收答案。GSM8K 的标准回复格式为 `{rationale} #### {answer}`。用 `####` 分割并去掉空白，取出最终答案。

### 3.4 实验

现在可以评估基础模型使用不同提示的表现了。

**生成超参数**　采样温度为 1.0，top-p 为 1.0，最大生成长度为 512。`r1_zero` 系列提示要求模型以 `</answer>` 结束答案，可以让 vLLM 在模型生成这个字符串时停止。

```python
# 参考 Dr. GRPO，在模型生成完整答案时停止。
# https://github.com/sail-sg/understand-r1-zero/blob/
#   c18804602b85da9e88b4aeeb6c43e2f08c594fbc/train_zero_math.py#L167
sampling_params['stop'] = ["</answer>"]
sampling_params['include_stop_str_in_output'] = True
```

这个终止字符串只用于 `r1_zero` 和 `r1_zero_three_shot` 提示。`question_only` 提示无需设置它。

#### 题目 `prompting_baselines` · 在 GSM8K 上运行 OLMo-2-0425-1B（5 分）

**（a）** 编写脚本，使用零样本 `question_only`、零样本 `r1_zero` 和少样本 `r1_zero_three_shot` 提示，评估 OLMo-2-0425-1B 在 GSM8K 上的表现。

运行脚本并观察输出。对每种提示，分别统计有多少条生成结果属于以下三类。（1）回答正确，格式奖励和正确性奖励均为 1。（2）格式奖励为 1，正确性奖励为 0。（3）格式奖励和正确性奖励均为 0。查看类别 2 至少十条样例，其中有多少实际上答对了，却没有被正确解析？类别 3 的情况又如何？

**提交内容**　几句话的分析、评估指标，以及几组提示和回复示例。

**（b）** 根据模型输出，描述每种提示下的模型行为。例如，只提供问题是否足以让模型回答？模型还会表现出哪些行为？零样本 `r1_zero` 和少样本 `r1_zero_three_shot` 提示分别如何塑造模型行为？

**提交内容**　几句话的分析，并给出支持分析的例子。

## 4 组相对策略优化

测量了仅用提示时的模型表现后，接下来通过训练提升表现。具体来说，我们希望优化模型的准确率，等价地说，就是它的期望奖励。

$$
J_\theta = \mathbb E_{x\sim\rho}\mathbb E_{y\sim\pi_\theta(y\mid x)}[r(y\mid x)].
\tag{1}
$$

其中，$\rho$ 是提示或题目 $x$ 的任务分布，$\pi_\theta$ 是我们的模型，$y$ 是对 $x$ 采样得到的回复或解答，$r(y\mid x)$ 表示 $y$ 是否是 $x$ 的正确答案。我们也将 $r$ 称为“奖励函数”。这个目标与之前所学的预训练目标很不一样。交叉熵损失 $\mathbb E_{x\sim\mathcal D}[-\log\pi_\theta(x)]$ 对从数据集 $\mathcal D$ 抽出的样本求期望，而准确率目标对模型自身生成的样本求期望。因此，我们需要借助强化学习来优化它。概括来说，强化学习从模型采样回复、用评分函数打分，并强化正确的回复。强化学习通常缓慢且难以调试，因此本次作业的一大部分会探索如何让它更快、更稳定。

由于强化学习涉及从模型采样，采样所用的提示也会影响其训练动态。语言模型研究中的一项发现是，当使用思维链提示时，对一个能力很强的基础模型做强化学习，可以显著提升其推理能力 [OpenAI 等，2024；DeepSeek-AI 等，2025]。因此，除了探索强化学习的核心算法思想，我们还会探索它与思维链提示等语言建模技术的相互作用。

### 4.1 推导同策略 GRPO

首先学习强化学习背后的数学，并逐步推导组相对策略优化算法（GRPO）。它是一种常用于训练语言模型的强化学习算法 [Z. Shao 等，2024]。

本节主要参考了两份对这些概念有更深入介绍的资料：OpenAI 的《Spinning Up in Deep RL》[J. Achiam，2018] 和 Nathan Lambert 的《Reinforcement Learning from Human Feedback (RLHF) Book》[N. Lambert，2024]。

#### 4.1.1 将语言模型视为策略

传统强化学习中的策略接收状态 $s_t$，输出动作 $a_t$。动作产生奖励 $r_t=r(s_t,a_t)$，并从下一状态分布中得到后继状态 $s_{t+1}\sim\operatorname{next\_state}(s_t,a_t)$。强化学习要优化策略，使其获得高奖励。

给定当前文本前缀 $y_{<t}=(y_1,\ldots,y_{t-1})$，参数为 $\theta$ 的因果语言模型 $\pi_\theta$ 定义下一词元 $y_t$ 的概率分布。在强化学习语境中，可将下一词元 $y_t$ 视为动作 $a_t$，将当前文本前缀 $y_{<t}$ 视为状态 $s_t$。因此，语言模型是一种基于类别分布的随机策略。

$$
a_t\sim\pi_\theta(\cdot\mid s_t),\qquad
\pi_\theta(a_t\mid s_t)=[\operatorname{softmax}(f_\theta(s_t))]_{a_t}.
\tag{2}
$$

用策略梯度优化策略时，需要两种基本操作。

1. **从策略采样**，即从上述类别分布中抽取一个动作 $a_t$。
2. **计算动作的对数似然**，即求 $\log\pi_\theta(a_t\mid s_t)$。

用大语言模型做强化学习时，$s_t$ 通常是目前已经生成的部分补全或解答，每个 $a_t$ 是解答中的下一词元。输出文本结束词元（例如 `<|end_of_text|>`）时，一个回合结束。对于 `r1_zero` 提示，输出 `</answer>` 时结束。

#### 4.1.2 轨迹

强化学习从某个起始分布 $s_0\sim\rho$ 中抽取一个初始状态。接着，从策略 $\pi_\theta$ 采样动作 $a_t$，按照下一状态分布 $s_{t+1}\sim\operatorname{next\_state}(s_t,a_t)$ 转移到下一状态，并重复这个过程。这一系列状态和动作形成一条有限时域的轨迹。

$$
\tau=(s_0,a_0,s_1,a_1,\ldots,s_T,a_T).
\tag{3}
$$

其中 $T$ 是轨迹长度。到 $a_T$ 时，模型输出了文本结束词元，或已达到词元生成上限。

这里的 $s_0\sim\rho$ 是包含待解数学题的提示 $x$，可能附带思维链提示或少样本示例。以该前缀为起点，逐个采样词元。下一状态由旧前缀与发出的词元拼接而成，即 $s_{t+1}=(s_t,a_t)$。轨迹也叫回合或 rollout，后文会交替使用这些术语。

#### 4.1.3 奖励与回报

在强化学习中，标量奖励 $r_t=r(s_t,a_t)$ 评价在状态 $s_t$ 采取的动作的即时质量。对于数学应用题这类可以验证结果的任务，中间推理步骤的奖励为零，直到输出答案，才在终止动作上获得可验证的奖励。

$$
r_T=r(s_T,a_T) \mathrel{:=}
\begin{cases}
1 & \text{若奖励函数判定轨迹 }\tau\text{ 与标准答案一致},\\
0 & \text{其他情况}.
\end{cases}
\tag{4}
$$

在本次作业中，最终答案正确时 $r_T=1$，否则为 0。回报 $R(\tau)$ 汇总整条轨迹上的奖励，这里就等于 $r_T$。

智能体的目标是最大化期望回报。

$$
J_\theta=\mathbb E_{\tau\sim\pi_\theta}[r(\tau)].
\tag{5}
$$

这里的 $\tau\sim\pi_\theta$ 表示轨迹分布：先采样 $s_0\sim\rho$，再从策略中采样动作、从下一状态分布中采样后继状态。对于本作业，先从数据集中采样数学题 $x\sim\rho$，然后逐个采样词元，直到回复结束。这一过程记为 $y\sim\pi_\theta(y\mid x)$。由此得到优化问题

$$
\theta^\ast=\arg\max_\theta J_\theta.
\tag{6}
$$

#### 4.1.4 策略梯度

有了上述符号和定义，就可以学习一种称为策略梯度的强化学习算法。作业的其余部分将沿用语言模型记法，用 $(x,y)$ 表示提示和回复。

回顾一下，我们想要优化模型的期望奖励，即准确率。

$$
J_\theta=\mathbb E_{x\sim\rho}\mathbb E_{y\sim\pi_\theta(y\mid x)}[r(y\mid x)].
\tag{7}
$$

其中 $r(y\mid x)$ 表示回复 $y$ 是否正确回答了提示 $x$。我们将对目标做梯度上升。

$$
\theta_{k+1}=\theta_k+\alpha\nabla_\theta J_{\theta_k}.
\tag{8}
$$

为此，需要用样本估计 $\nabla_\theta J_{\theta_k}$。把梯度重写成样本上的期望，就得到以 REINFORCE 论文 [R. J. Williams，1992] 命名的“REINFORCE 策略梯度”。

$$
\nabla_\theta\mathbb E_{x\sim\rho}\mathbb E_{y\sim\pi_\theta(y\mid x)}[r(y\mid x)]
=
\mathbb E_{x\sim\rho}\mathbb E_{y\sim\pi_\theta(y\mid x)}
[r(y\mid x)\nabla_\theta\log\pi_\theta(y\mid x)].
\tag{9}
$$

推导之前，先看这个式子给出的直观算法 REINFORCE。先从数据集采样问题 $x$，再从模型采样答案 $y$，计算这些样本上 $r(y\mid x)\nabla_\theta\log\pi_\theta(y\mid x)$ 的平均值，然后做一次梯度更新。式子中的奖励 $r(y\mid x)$ 使高奖励回复 $y$ 的对数概率获得更高权重。重复此过程、进行多次梯度更新，就得到一个基本的强化学习训练循环。

为了推导 REINFORCE 策略梯度，可以使用对数导数技巧。回忆 $\log f(x)$ 的导数是 $f'(x)/f(x)$。

$$
\nabla_\theta\pi_\theta(y\mid x)
=\pi_\theta(y\mid x)\nabla_\theta\log\pi_\theta(y\mid x).
\tag{10}
$$

直接应用这个恒等式可得

$$
\nabla_\theta\mathbb E_{y\sim\pi_\theta(y\mid x)}[r(y\mid x)]
=\sum_y\nabla_\theta\pi_\theta(y\mid x)r(y\mid x)
\tag{11}
$$

$$
=\sum_y\pi_\theta(y\mid x)\nabla_\theta\log\pi_\theta(y\mid x)r(y\mid x)
\tag{12}
$$

$$
=\mathbb E_{y\sim\pi_\theta(y\mid x)}
[r(y\mid x)\nabla_\theta\log\pi_\theta(y\mid x)].
\tag{13}
$$

这些式子省略了对提示求期望 $\mathbb E_{x\sim\rho}$，因为它与 $\nabla_\theta$ 可以交换次序。

给定一批提示 $x^{(1)},\ldots,x^{(B)}\overset{\mathrm{iid}}{\sim}\rho$，每个提示对应 $G$ 条回复 $y^{(i,j)}\overset{\mathrm{iid}}{\sim}\pi_\theta(y\mid x^{(i)})$，策略梯度的样本估计为

$$
\hat g\leftarrow\frac1{BG}\sum_{i=1}^B\sum_{j=1}^G
r(y^{(i,j)}\mid x^{(i)})\nabla_\theta\log\pi_\theta(y^{(i,j)}\mid x^{(i)}).
\tag{14}
$$

它提高了高奖励回复的权重。推导 GRPO 时，我们从这个基本的策略梯度估计量出发，逐步做修改。

#### 4.1.5 基线

基本的 REINFORCE 策略梯度估计量具有正确的期望 $\nabla_\theta J_\theta$，但方差很高，会使强化学习不稳定。为了稳定训练、降低方差，可以使用基线。

最简单的基线是从奖励中减去常量 $b$。

$$
\mathbb E_{x\sim\rho}\mathbb E_{y\sim\pi_\theta(y\mid x)}
[(r(y\mid x)-b)\nabla_\theta\log\pi_\theta(y\mid x)].
\tag{15}
$$

例如，设 $b=0.5$，且奖励 $r$ 是二值的，正确取 1、错误取 0。使用这一估计量时，从模型采样回复，再以 0.5 的权重提高正确回复的概率，以 $-0.5$ 的权重降低错误回复的概率。原始梯度估计量则给正确回复权重 1，给错误回复权重 0。

只要基线 $b$ 与动作或回复 $y$ 无关，减去它就能保持估计量的期望。$b$ 可以是常量，也可以是 $x$ 或策略的函数。

$$
\mathbb E_{x\sim\rho}\mathbb E_{y\sim\pi_\theta(y\mid x)}
[(r(y\mid x)-b)\nabla_\theta\log\pi_\theta(y\mid x)]
=
\mathbb E_{x\sim\rho}\mathbb E_{y\sim\pi_\theta(y\mid x)}
[r(y\mid x)\nabla_\theta\log\pi_\theta(y\mid x)].
\tag{16}
$$

这直接来自下面的恒等式。第一步是反向使用前面的对数导数技巧。

$$
\mathbb E_{y\sim\pi_\theta(y\mid x)}[\nabla_\theta\log\pi_\theta(y\mid x)]
=\nabla_\theta\mathbb E_{y\sim\pi_\theta(y\mid x)}[1]=0.
\tag{17}
$$

基线保持估计量的期望，但可以增大或减小方差。具体来说，将策略梯度估计量写成样本均值 $\frac1n\sum_{i=1}^n Z_i$，其中 $Z_i$ 对应样本 $(x,y)$ 上的 $(r(y\mid x)-b)\nabla_\theta\log\pi_\theta(y\mid x)$，则估计量的方差为 $(\mathbb E[Z_i^2]-\mathbb E[Z_i]^2)/n$。下一题将探索基线在什么情况下增大或减小方差。

##### 题目 `baseline_calcs` · 计算策略梯度估计量的方差（5 分）

设 $\pi_\theta$ 为二元动作空间 $\mathcal A=\{0,1\}$ 上的策略，且 $\pi_\theta(A=1)=p=\sigma(\theta)$，其中 $\sigma(\theta)=1/(1+e^{-\theta})$ 是 sigmoid 函数。二值奖励函数给动作 $A=1$ 奖励 1，其他情况给 0，即 $r(A)=\mathbf 1\{A=1\}$。

**（a）** 给定 $n$ 个样本 $A_i\overset{\mathrm{iid}}{\sim}\pi_\theta$，设策略梯度估计量为

$$
\frac1n\sum_{i=1}^n r(A_i)\nabla_\theta\log\pi_\theta(A_i).
\tag{18}
$$

这个估计量的方差是多少？

**提交内容**　用 $n$ 和 $p$ 表示的公式，以及推导过程。

**（b）** 给定 $n$ 个样本 $A_i\overset{\mathrm{iid}}{\sim}\pi_\theta$，设经过基线调整的策略梯度估计量为

$$
\frac1n\sum_{i=1}^n(r(A_i)-b)\nabla_\theta\log\pi_\theta(A_i).
\tag{19}
$$

这个估计量的方差是多少？

**提交内容**　用 $n$、$b$ 和 $p$ 表示的公式，以及推导过程和简短讨论。

**（c）** 代入“总体均值”基线 $b=p$，得到的方差是多少？与未调整的策略梯度估计量相比，这个方差总是更低、总是更高，还是会随 $p$ 变化而有时更高、有时更低？

**GRPO 中的基线**

GRPO 的第一个组成部分是使用“组均值”基线。

$$
\hat g\leftarrow\frac1{BG}\sum_{i=1}^B\sum_{j=1}^G
\bigl(r(y^{(i,j)}\mid x^{(i)})-\mu_i\bigr)
\nabla_\theta\log\pi_\theta(y^{(i,j)}\mid x^{(i)}).
\tag{20}
$$

其中 $\mu_i=\frac1G\sum_{j=1}^G r(y^{(i,j)}\mid x^{(i)})$，即模型在提示 $x^{(i)}$ 上的平均奖励。尽管 $\mu_i$ 依赖于回复 $y$，这个估计量的期望仍等于原期望乘以一个缩放因子 $(G-1)/G$。

$$
\mathbb E_{y^{(1)},\ldots,y^{(G)}\sim\pi_\theta(y\mid x)}
\left[\frac1G\sum_{j=1}^G\bigl(r(y^{(j)}\mid x)-\mu_i\bigr)
\nabla_\theta\log\pi_\theta(y^{(j)}\mid x)\right]
\tag{21}
$$

$$
=\frac1G\sum_{j=1}^G
\mathbb E_{y^{(2)},\ldots,y^{(G)}\sim\pi_\theta(y\mid x)}
\left[\mathbb E_{y^{(1)}\sim\pi_\theta(y\mid x)}
\bigl[(r(y^{(1)}\mid x)-\mu_i)\nabla_\theta\log\pi_\theta(y^{(1)}\mid x)\bigr]\right]
\tag{22}
$$

$$
=\frac1G\sum_{j=1}^G\mathbb E_{y^{(1)}\sim\pi_\theta(y\mid x)}
\left[\left(r(y^{(1)}\mid x)-\frac1G r(y^{(1)}\mid x)\right)\nabla_\theta\log\pi_\theta(y^{(1)}\mid x)\right]
\tag{23}
$$

$$
=\frac{G-1}{G}\mathbb E_{y\sim\pi_\theta(y\mid x)}
[r(y\mid x)\nabla_\theta\log\pi_\theta(y\mid x)].
\tag{24}
$$

这些经组均值调整的奖励通常称为“优势”，表示这条轨迹比平均奖励高出多少。

#### 4.1.6 优势归一化

GRPO 的下一项修改是在减去组均值后，再除以组内标准差。

$$
\hat g\leftarrow\frac1{BG}\sum_{i=1}^B\sum_{j=1}^G
\frac{r(y^{(i,j)}\mid x^{(i)})-\mu_i}{\operatorname{std}_i}
\nabla_\theta\log\pi_\theta(y^{(i,j)}\mid x^{(i)}).
\tag{25}
$$

其中 $\operatorname{std}_i=\sqrt{\frac1G\sum_{j=1}^G(r(y^{(i,j)}\mid x^{(i)})-\mu_i)^2}$。默认的 `torch.std` 为了做偏差校正，使用了略有不同的样本标准差公式。实现时请使用 `torch.std` 的默认设置。除以标准差会改变估计量的期望，所以更新不再沿着原始目标 $J_\theta$（期望奖励）的梯度方向上升。可以把这一修改看作稳定训练的手段。假设各个梯度向量独立同分布且服从高斯分布，除以组内标准差可以让各组的梯度更新范数大致相当。下一节会进一步讨论优势归一化。

#### 4.1.7 序列归一化

GRPO 还有一个似乎继承自早期大语言模型 PPO 实现的细节，称为序列归一化。先将 $\log\pi_\theta(y^{(i,j)}\mid x^{(i)})$ 展开为各时间步之和，回顾目前的策略梯度估计量。

$$
\hat g\leftarrow\frac1{BG}\sum_{i=1}^B\sum_{j=1}^G
\frac{r(y^{(i,j)}\mid x^{(i)})-\mu_i}{\operatorname{std}_i}
\nabla_\theta\sum_{t=1}^{\operatorname{len}(y^{(i,j)})}
\log\pi_\theta(y_t^{(i,j)}\mid x^{(i)},y_{<t}^{(i,j)}).
\tag{26}
$$

GRPO 进一步加入序列长度归一化项。

$$
\hat g\leftarrow\frac1{BG}\sum_{i=1}^B\sum_{j=1}^G
\frac{r(y^{(i,j)}\mid x^{(i)})-\mu_i}{\operatorname{std}_i}
\nabla_\theta\left(
\frac1{\operatorname{len}(y^{(i,j)})}
\sum_{t=1}^{\operatorname{len}(y^{(i,j)})}
\log\pi_\theta(y_t^{(i,j)}\mid x^{(i)},y_{<t}^{(i,j)})
\right).
\tag{27}
$$

这项修改会进一步改变期望。相比短序列中的词元，长序列中的词元权重更低。下一节将讨论这一选择，并通过消融实验考察它的效果。眼下先按原始论文实现标准 GRPO，所以会包含序列归一化。

#### 4.1.8 将各个部分合在一起

GRPO 还有一个组成部分尚未讨论，即带裁剪的重要性重加权。后面讨论异策略强化学习时会介绍这一部分。简而言之，异策略强化学习通过对每个推理批次做多次梯度更新来加速训练。同策略强化学习对每个推理批次只做一次更新。“异策略”指从第二次更新开始，推理批次里的样本已经来自较早版本的模型。重要性重加权就是对梯度估计量做的一项修改，使其可以使用较早采样的样本。我们目前只做同策略强化学习，暂时用不到重要性重加权。

现在已具备实现同策略 GRPO 所需的所有组成部分，如算法 1 所示。

##### 算法 1 · 同策略组相对策略优化（GRPO）

**输入**　初始策略模型 $\pi_{\theta_0}$、奖励函数 $r$、任务分布（或数据集）$\rho$、学习率 $\alpha$。  
**输出**　$\pi_\theta$。

1. 初始化策略模型 $\pi_\theta\leftarrow\pi_{\theta_0}$。
2. 对 `step` 从 1 到 `n_grpo_steps` 重复以下步骤。
3. 从 $\rho$ 中独立同分布地采样一批问题 $x^{(1)},\ldots,x^{(B)}$。
4. 对每道题采样 $G$ 条输出，$y^{(i,1)},\ldots,y^{(i,G)}\overset{\mathrm{iid}}{\sim}\pi_\theta(y\mid x^{(i)})$。
5. 计算同策略 GRPO 的策略梯度估计量。

   $$
   \hat g\leftarrow\frac1{BG}\sum_{i=1}^B\sum_{j=1}^G
   \frac1{\operatorname{len}(y^{(i,j)})}
   \sum_{t=1}^{\operatorname{len}(y^{(i,j)})}
   \frac{r(y^{(i,j)}\mid x^{(i)})-\mu_i}{\operatorname{std}_i}
   \nabla_\theta\log\pi_\theta(y_t^{(i,j)}\mid x^{(i)},y_{<t}^{(i,j)}).
   \tag{28}
   $$

   其中，组均值为

   $$
   \mu_i=\frac1G\sum_{j=1}^G r(y^{(i,j)}\mid x^{(i)}),
   \tag{29}
   $$

   组标准差为

   $$
   \operatorname{std}_i=\sqrt{\frac1G\sum_{j=1}^G(r(y^{(i,j)}\mid x^{(i)})-\mu_i)^2}.
   \tag{30}
   $$

6. 用你选择的优化器更新 $\theta$。下面给出随机梯度上升的更新式。

   $$
   \theta\leftarrow\theta+\alpha\hat g.
   \tag{31}
   $$

### 4.2 实现同策略 GRPO

#### 4.2.1 使用 Hugging Face 模型

之前的作业使用 `cs336_basics` 中自己实现的语言模型，本次作业将直接使用 Hugging Face 的 `transformers` 库加载预训练基础模型。你也可以自行实现 Transformer 和预训练权重加载器，只需确保架构与 OLMo-2-0425-1B 一致。

要加载 Hugging Face 模型和分词器，可以使用 `cs336_alignment/checkpoint.py` 中的起始代码。模型用 bfloat16 和 FlashAttention-2 来节省显存。

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def get_model_and_tokenizer(model_id_or_dir: str, device: str):
    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_dir,
        device_map=device,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager" if device=='cpu' else "flash_attention_2",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_dir)
    return model, tokenizer
```

`model_id_or_dir` 可以是 `allenai/OLMo-2-0425-1B` 这样的模型名，也可以是目录路径。通常，该目录由 `save_pretrained` 生成。可以调用它保存训练好的模型。

```python
# 保存模型权重。
model.save_pretrained(save_directory=output_dir)
tokenizer.save_pretrained(save_directory=output_dir)
```

首先实现一个辅助函数，用预训练分词器对输入提示和回复进行分词。提示与回复分别分词，两者都不添加特殊词元，然后直接拼接为 `prompt_ids + response_ids`，中间不插入 EOS、BOS 或分隔词元。还需要构造一个与位移后的标签对齐的布尔掩码 `response_mask`。标签词元来自回复的位置为 `True`，来自提示或填充的位置为 `False`。训练循环用这个掩码只在回复词元上计算损失。

##### 题目 `tokenize_prompt_and_output` · 提示和输出的分词（1 分）

**提交内容**　实现 `tokenize_prompt_and_output`，分别对提示和输出分词，不插入特殊词元地将两者拼接，并构造 `response_mask`。推荐接口如下。

```python
def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizer,
) -> dict[str, torch.Tensor]:
```

对提示和输出字符串分词，构造与标签对齐的掩码。回复词元对应位置为 1，其他词元（提示或填充）对应位置为 0。

**参数**

- `prompt_strs: list[str]`，提示字符串列表。
- `output_strs: list[str]`，输出字符串列表。
- `tokenizer: PreTrainedTokenizer`，用于分词的分词器。

**返回值**　`dict[str, torch.Tensor]`。设 `prompt_and_output_lens` 是各组分词后的提示与输出拼接起来的长度列表，返回字典应有以下键。

- `input_ids`：形状为 `(batch_size, max(prompt_and_output_lens) - 1)` 的 `torch.Tensor`。分词后的提示与输出，切掉最后一个词元。
- `labels`：形状为 `(batch_size, max(prompt_and_output_lens) - 1)` 的 `torch.Tensor`。位移后的输入 ID，也就是去掉首个词元的输入 ID。
- `response_mask`：形状为 `(batch_size, max(prompt_and_output_lens) - 1)` 的 `torch.Tensor`。与 `labels` 对齐，对应标签属于回复时取 1，否则取 0。

实现适配器 `adapters.run_tokenize_prompt_and_output`，然后执行 `uv run pytest -k test_tokenize_prompt_and_output`，确认通过测试。

输入分词后，可以这样送入模型。

```python
input_ids = train_batch["input_ids"].to(device)
labels = train_batch["labels"].to(device)
logits = model(input_ids).logits
```

接下来实现一个函数，计算模型赋予回复每个词元的对数概率。这是计算策略梯度所需的基本操作。在强化学习中，记录每个词元位置的熵也常常有用，因此这个函数还需要实现 `return_token_entropy` 选项。

##### 题目 `get_response_log_probs` · 回复的对数概率和熵（1 分）

**提交内容**　实现 `get_response_log_probs`，从因果语言模型取得每个词元在给定此前词元时的条件对数概率，并可选择返回模型下一词元分布的熵。推荐接口如下。

```python
def get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
```

**参数**

- `model: PreTrainedModel`，用于评分的 Hugging Face 模型。将它放在正确的设备上，在无需计算梯度时使用[推理模式](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html#inference-mode)。
- `input_ids: torch.Tensor`，形状为 `(batch_size, sequence_length)`，由你的分词函数生成的提示和回复拼接词元。
- `labels: torch.Tensor`，形状为 `(batch_size, sequence_length)`，由你的分词函数生成的标签。
- `return_token_entropy: bool`，为 `True` 时同时返回各词元位置的熵。

**返回值**　`dict[str, torch.Tensor]`，包含以下键。

- `"log_probs"`：形状为 `(batch_size, sequence_length)`，各位置的条件对数概率 $\log p_\theta(x_t\mid x_{<t})$。
- `"token_entropy"`：可选，形状为 `(batch_size, sequence_length)`，各词元位置的熵。仅在 `return_token_entropy=True` 时返回。

实现适配器 `adapters.run_get_response_log_probs`，然后执行 `uv run pytest -k test_get_response_log_probs`，确认通过测试。

#### 4.2.2 在强化学习循环中使用 vLLM

强化学习循环还需要生成采样轨迹。这里把 Hugging Face 模型和优化器放在一张 GPU 上用于训练，把 vLLM（包含模型和 KV 缓存）放在另一张 GPU 上。除了前面介绍的 vLLM 初始化与生成函数，每次推理前还需要在两张设备间同步权重。下面的权重同步接口来自 `cs336_alignment/vllm_utils.py`。

```python
@dataclass
class VLLMServer:
    gpu: int = 1  # GPU 0 用于训练，GPU 1 用于推理。

    # 在训练 GPU 与 vLLM 之间创建 NCCL 权重传输组。
    def init_weight_sync(self, policy_device: str): ...

    # 将当前 Hugging Face 策略的权重复制到 vLLM 服务器，
    # 并重置依赖旧权重的 vLLM 缓存。
    def sync_policy_weights(self, policy: torch.nn.Module) -> None: ...

    # 使用 vLLM 当前的权重生成采样轨迹。
    def generate_completions(
        self,
        prompts: list[str],
        sampling_params: dict,
        batch_size: int | None = None,
    ) -> list[VLLMCompletion]: ...
```

与提示实验一样，采样温度为 1.0，top-p 为 1.0，最大生成长度为 512。提示要求模型以 `</answer>` 结束答案，可以让 vLLM 在模型输出这个字符串时停止。

```python
# 参考 Dr. GRPO，在模型生成完整答案时停止。
# https://github.com/sail-sg/understand-r1-zero/blob/
#   c18804602b85da9e88b4aeeb6c43e2f08c594fbc/train_zero_math.py#L167
sampling_params['stop'] = ["</answer>"]
sampling_params['include_stop_str_in_output'] = True
```

#### 4.2.3 GRPO 的组成部分

接下来实现用于计算 GRPO 损失各部分的组件。作业后面会实现一些变体，例如不同的优势归一化方式或重要性重加权方法。下面的接口使用参数指定变体，便于切换实现，尽量复用代码。本部分只需实现标准 GRPO。

第一步是实现一个辅助函数，用于计算回复的奖励。

##### 题目 `compute_rollout_rewards` · 计算轨迹奖励（1 分）

**提交内容**　实现 `compute_rollout_rewards`，计算每条采样回复的原始奖励。推荐接口如下。

```python
def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
```

计算一列采样回复的奖励，并返回各奖励组成部分的元数据。

**参数**

- `reward_fn: Callable[[str, str], dict[str, float]]`，根据标准答案给采样回复打分，生成带有 `"reward"`、`"format_reward"` 和 `"answer_reward"` 三个键的字典。
- `rollout_responses: list[str]`，从策略采样得到的轨迹。列表长度为 `rollout_batch_size = n_prompts_per_rollout_batch * group_size`。
- `repeated_ground_truths: list[str]`，各样例的标准答案。列表长度为 `rollout_batch_size`，因为每个样例的标准答案重复了 `group_size` 次。

**返回值**　`tuple[torch.Tensor, dict[str, float]]`。

- `raw_rewards`，形状为 `(rollout_batch_size,)`，每条采样回复未经归一化的奖励。
- `metadata`，要记录的奖励统计量。至少包含整个采样批次的平均总奖励和平均格式奖励。

实现适配器 `adapters.run_compute_rollout_rewards`，然后执行 `uv run pytest -k compute_rollout_rewards`，确认通过测试。

接下来实现 GRPO 核心的数学部分，即把奖励归一化为优势。上一步输出的奖励已经展平，因此需要用组大小将它们恢复成分组的形状，再做归一化。测试要求支持 `baseline = "mean"` 与 `advantage_normalizer = "std"`。注意在除法前给每组标准差加上 `advantage_eps`，避免除以零。

##### 题目 `compute_group_normalized_rewards_grpo` · 组内归一化（1 分）

**提交内容**　实现 `compute_group_normalized_rewards`，在各组内对原始奖励做归一化，并返回归一化奖励以及你认为有用的元数据。

现在只需支持 `baseline = "mean"` 和 `advantage_normalizer = "std"`。对于不支持的输入，可以抛出 `NotImplementedError`。后续会实现其他选项并做消融。记得给归一化分母加上 `advantage_eps`，避免除以零。推荐接口如下。

```python
def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
):
```

按指定设置，在各组内应用基线和归一化来计算优势。

**参数**

- `raw_rewards: torch.Tensor`，形状为 `(rollout_batch_size,)`，每条采样回复未经归一化的奖励，其中 `rollout_batch_size = n_prompts_per_rollout_batch * group_size`。
- `group_size: int`，每道题（每组）的回复数。
- `baseline: Literal["mean", "none"]`。本题支持 `mean`，即减去每组的平均奖励。后续的 `none` 表示不减基线。
- `advantage_eps: float`，防止归一化时除以零的小常数。
- `advantage_normalizer: Literal["std", "none", "mean"]`。本题支持 `std`，即除以每组标准差。后续的 `none` 表示不归一化，`mean` 表示除以每组平均奖励。

**返回值**　`tuple[torch.Tensor, dict[str, float]]`。

- `advantages`，形状为 `(rollout_batch_size,)`，每条采样回复经组归一化后的奖励。
- `metadata`，自己选择要记录的其他统计量，例如奖励的均值、标准差、最大值和最小值。

实现适配器 `adapters.run_compute_group_normalized_rewards`，然后执行 `uv run pytest -k compute_group_normalized_rewards_grpo`，确认通过测试。

接下来实现计算逐词元策略梯度损失的函数。算法 1 给出的是梯度估计量，本题要写出逐词元损失，使其求梯度后得到 GRPO 梯度估计量的各项，随后再对所有词元汇总。这个表达式用来通过求导获得策略梯度，训练过程中并不要求它像传统损失那样持续下降。

要实现的具体目标为

$$
J^{\mathrm{GRPO\text{-}on\text{-}policy}}_\theta
=\frac1{BG}\sum_{i=1}^B\sum_{j=1}^G
\frac1{\operatorname{len}(y^{(i,j)})}
\sum_{t=1}^{\operatorname{len}(y^{(i,j)})}
\frac{r(y^{(i,j)}\mid x^{(i)})-\mu_i}{\operatorname{std}_i}
\log\pi_\theta(y_t^{(i,j)}\mid x^{(i)},y_{<t}^{(i,j)}).
\tag{32}
$$

可以验证，对它求导即得到算法 1 的梯度项。PyTorch 优化器执行梯度下降，所以实现应返回该目标的相反数作为损失。`compute_policy_gradient_loss` 计算各序列中每个词元的损失项，`aggregate_loss_across_microbatch_sequence` 再对词元与序列平均这些损失。

##### 题目 `compute_policy_gradient_loss_on_policy` · 同策略设置下的策略梯度（1 分）

**提交内容**　实现 `compute_policy_gradient_loss`，根据原始奖励或预先算好的优势，计算逐词元策略梯度损失。

目前假设所有轨迹都按同一策略采样，只需支持 `importance_reweighting_method = "none"`，可以忽略旧对数概率和裁剪参数。对不支持的输入，可以抛出 `NotImplementedError`。后续会实现裁剪。推荐接口如下。

```python
def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
```

计算每个词元的策略梯度损失，其中 `raw_rewards_or_advantages` 是原始奖励或已经归一化的优势。

**参数**

- `raw_rewards_or_advantages: torch.Tensor`，形状为 `(batch_size,)` 或 `(batch_size, 1)`，每条采样回复的标量奖励或优势。
- `policy_log_probs: torch.Tensor`，形状为 `(batch_size, sequence_length)`，每个词元的对数概率。
- `importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"]`。`"none"` 不做重加权；`"noclip"` 做重要性重加权但不裁剪；`"grpo"` 做 PPO／GRPO 风格的词元级重加权和裁剪；`"gspo"` 做 GSPO 风格的序列级重加权和裁剪。
- `old_log_probs: torch.Tensor | None`，除 `importance_reweighting_method = "none"` 之外，该参数均为必填，形状为 `(batch_size, sequence_length)`。
- `cliprange: float | None = None`，裁剪参数 $\varepsilon$，在 `importance_reweighting_method` 为 `"grpo"` 或 `"gspo"` 时必填。
- `response_mask: torch.Tensor | None = None`，可选的回复词元掩码，形状为 `(batch_size, sequence_length)`。如果 GSPO 实现只在回复词元上平均序列对数比率，则必须提供此掩码。

**返回值**　`tuple[torch.Tensor, dict[str, torch.Tensor]]`。

- `per_token_policy_gradient_loss`，形状为 `(batch_size, sequence_length)`，逐词元策略梯度损失，在训练循环中沿批次和序列两个维度汇总。
- `metadata`，损失函数的统计量，例如裁剪比例的各组成部分。

实现适配器 `adapters.run_compute_policy_gradient_loss`，然后执行 `uv run pytest -k test_compute_policy_gradient_loss_on_policy`，确认通过测试。

最后实现对词元和序列做汇总的函数。标准 GRPO 会先对每个序列里的词元求平均，再对序列求平均。后面还会实现直接除以常数的替代方法。从推导可以看出，这更接近一开始要估计的策略梯度。

##### 题目 `aggregate_loss_across_microbatch_sequence` · 汇总词元和序列上的损失（0.5 分）

**提交内容**　实现 `aggregate_loss_across_microbatch`，接收逐词元策略梯度损失和回复掩码，输出平均损失。目前使用标准 GRPO 的聚合方式，先在每个序列内求平均，再对序列求平均，所以可以假设 `loss_normalization = "sequence"`。对于不支持的输入，可以抛出 `NotImplementedError`。推荐接口如下。

```python
def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
```

根据回复掩码与损失归一化策略，汇总逐词元策略梯度损失。

**参数**

- `per_token_policy_gradient_loss: torch.Tensor`，形状为 `(batch_size, sequence_length)`，逐词元策略梯度损失，在训练循环中沿批次与序列维度汇总。
- `mask`，形状为 `(batch_size, sequence_length)` 的 `torch.Tensor`，表示哪些位置应纳入损失。
- `loss_normalization: Literal["sequence", "constant"] = "sequence"`。`"sequence"` 先在每个序列内平均损失，再对序列求平均。`"constant"` 用常数归一化总损失。
- `normalization_constant: int | None = None`，总损失的除数。`loss_normalization = "constant"` 时必填。

**返回值**　`loss: torch.Tensor`，包含平均损失的标量。确保可以对该损失调用 `backward`。

实现适配器 `adapters.run_aggregate_loss_across_microbatch`，然后执行 `uv run pytest -k test_aggregate_loss_across_microbatch_sequence`，确认通过测试。

#### 4.2.4 GRPO 训练步骤

现在可以把组件组合成一个完整的训练步骤了。

**梯度累积**

推理需要较大的批大小才能充分利用 GPU。同策略强化学习下，训练批大小与推理批大小相同，GPU 没有足够的显存一次算出整个批次上的梯度。因此，要把一个批次分成多个微批次并累积梯度。难点在于正确归一化，确保累积出的梯度等同于在整个批次上一并计算的梯度。

在 PyTorch 中实现梯度累积并不复杂。每个权重张量有一个保存梯度的 `.grad` 属性。调用 `loss.backward()` 之前，`.grad` 为 `None`。调用后，`.grad` 包含梯度。通常会执行一次优化器更新，然后用 `optimizer.zero_grad()` 清空梯度，从而重置各个权重张量的 `.grad` 属性。

```python
# 前向传播。
logits = model(inputs)
loss = loss_fn(logits, labels)
# 反向传播。
loss.backward()
# 更新权重。
optimizer.step()
# 清空梯度，为下一轮迭代做准备。
optimizer.zero_grad()
```

要实现梯度累积，将批次切成 $k$ 个微批次，整个批次只调用一次 `optimizer.step()` 和 `optimizer.zero_grad()`。假设使用序列归一化，先平均每个序列的损失，再对序列求平均。计算微批次平均损失后，还需要按序列数量重新加权。

```python
gradient_accumulation_steps = 4
microbatch_size = len(inputs) // gradient_accumulation_steps
for i in range(0, len(inputs), microbatch_size):
    inputs_microbatch = inputs[i:i+microbatch_size]
    labels_microbatch = labels[i:i+microbatch_size]
    # 前向传播。
    logits = model(inputs_microbatch)
    loss = loss_fn(logits, labels_microbatch) * (len(inputs_microbatch) / len(inputs))
    # 反向传播。
    loss.backward()
# 整个批次只更新一次权重。
optimizer.step()
# 整个批次只清空一次梯度。
optimizer.zero_grad()
```

后面改用常数归一化时，微批次代码也会略作调整，以适应不同的归一化方式。

**实现训练步骤**

接下来的函数给定一批采样轨迹，执行一个 GRPO 训练步骤。它接收模型、分词器、优化器、奖励函数、提示、采样轨迹和各项超参数，累积梯度并执行一次优化器更新。按照上面的做法实现梯度累积，以免显存不足。优化器更新前，函数还应按 `max_grad_norm` 裁剪梯度范数。函数应返回这个批次的训练损失和元数据，以便记录日志。训练步骤至少应记录以下指标。

- 损失。
- 梯度范数。
- 词元熵。
- 训练奖励，包括总奖励和格式奖励。

也可以记录其他指标。例如，可以记录 $k$ 从 1 到 `group_size` 的 pass@$k$，即前 $k$ 条采样轨迹中至少有一条正确回复的提示所占的比例。

##### 题目 `grpo_train_step_standard_on_policy` · GRPO 训练步骤（5 分）

**提交内容**　给定模型、分词器和采样轨迹，执行一次策略梯度批次更新。本部分只需实现标准同策略 GRPO，即 `baseline = "mean"`、`advantage_normalizer = "std"`、`importance_reweighting_method = "none"`、`loss_normalization = "sequence"`。对于不支持的输入，可以抛出 `NotImplementedError`。推荐接口如下。

```python
def grpo_train_step(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    optimizer: Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    # 奖励归一化
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    # 重要性重加权和裁剪
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    # 损失归一化
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
```

对 `gradient_accumulation_steps` 个微批次执行前向和反向传播。

**参数**

- `model: PreTrainedModel`，要训练的 Hugging Face 模型。
- `tokenizer: PreTrainedTokenizer`，用于分词的分词器。
- `optimizer: Optimizer`，模型的优化器。
- `gradient_accumulation_steps: int`，每次优化器更新包含的微批次数。
- `max_grad_norm: float | None`，若非 `None`，调用 `optimizer.step()` 之前将梯度范数裁剪到该值。
- `reward_fn: Callable[[str, str], dict[str, float]]`，根据标准答案对采样回复评分，返回带有 `"reward"`、`"format_reward"` 和 `"answer_reward"` 的字典。
- `repeated_prompts: list[str]`，各样例的提示。每个样例的提示重复 `group_size` 次，所以列表长度为 `rollout_batch_size`。
- `rollout_responses: list[str]`，从策略采样的轨迹，列表长度为 `rollout_batch_size = n_prompts_per_rollout_batch * group_size`。
- `repeated_ground_truths: list[str]`，各样例的标准答案。每个样例的标准答案重复 `group_size` 次，所以列表长度为 `rollout_batch_size`。
- `group_size: int`，每道题（每组）的回复数。
- `baseline: Literal["mean", "none"]`。`mean` 表示减去各组的平均奖励，`none` 表示不减。
- `advantage_eps: float`，防止归一化时除以零的小常数。
- `advantage_normalizer: Literal["std", "none", "mean"]`。`std` 表示除以每组标准差，`none` 表示不归一化，`mean` 表示除以每组平均奖励。
- `importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"]`。`"none"` 不做重加权；`"noclip"` 做重要性重加权但不裁剪；`"grpo"` 做 PPO／GRPO 风格的词元级重加权和裁剪；`"gspo"` 做 GSPO 风格的序列级重加权和裁剪。
- `old_log_probs: torch.Tensor | None`，除 `importance_reweighting_method = "none"` 之外，该参数均为必填，形状为 `(batch_size, sequence_length)`。
- `cliprange: float | None = None`，裁剪参数 $\varepsilon$，在 `importance_reweighting_method` 为 `"grpo"` 或 `"gspo"` 时必填。
- `loss_normalization: Literal["sequence", "constant"] = "sequence"`。`"sequence"` 先在每个序列内平均损失，再对序列求平均。`"constant"` 用训练期间固定不变的常数归一化总损失。
- `normalization_constant: int | None = None`，总损失的除数。`loss_normalization = "constant"` 时必填。

**返回值**　`tuple[torch.Tensor, dict[str, torch.Tensor]]`。

- `loss`，标量张量。经梯度累积调整后的批次损失，返回它以便记录。
- `metadata`，包含底层损失函数的元数据、裁剪前的梯度范数，以及你想记录的其他统计量的字典。

实现适配器 `adapters.run_grpo_train_step`，然后执行 `uv run pytest -k test_grpo_train_step_standard_on_policy`，确认通过测试。

### 4.3 实验

现在可以搭建完整的 GRPO 训练循环了。它应当完成以下工作。

- 加载模型和数据集。
- 初始化日志记录（例如 W&B）、vLLM 服务器和优化器。
- 执行强化学习训练循环。

下面给出推荐超参数。如果训练脚本正确，使用这些超参数时，大多数随机种子下的验证奖励应随训练时间增加。

```python
n_train_examples = 6400
n_val_examples = 1024
num_rollout_steps = 200
learning_rate = 1e-5
rollout_batch_size = train_batch_size = 256
group_size = 8
gradient_accumulation_steps = 32
sampling_temperature = 1.0
sampling_max_tokens = 512
max_grad_norm = 1.0
optimizer = torch.optim.AdamW(
    policy.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=0.0
)
```

`rollout_batch_size` 和 `train_batch_size` 以回复为单位。也就是说，`rollout_batch_size = train_batch_size = 256` 表示 32 条提示，每条对应 8 条采样轨迹。

一个合理的默认设置是每 10 个采样批次评估一次验证集。思维链和强化学习的评估可能有较大波动，因此至少要评估 1,024 条验证样例。除了记录上一小节列出的指标，还可以记录采样轨迹，以便定性了解模型在做什么。一个合理的默认设置是每 40 个采样批次记录一次当前批次的训练轨迹。可以用 `data/gsm8k/train.jsonl` 作为训练样例，用 `data/gsm8k/test.jsonl` 作为验证样例。

策略梯度估计量可能有很高的方差，加上强化学习会强化自身采样出的行为，不同训练运行的变化趋势往往也有很大的方差。因此，确认脚本正确后，请用 **4 个随机种子**运行强化学习循环。脚本在固定种子下无法完全复现也没关系，也可以把实验跑 4 次。绘图时，应以某种方式体现各次运行之间的变化幅度。例如：

- 绘制 4 次运行的均值，也绘制各次运行的实际轨迹。为便于阅读，可以单独画一张图表示各次运行，或降低不透明度、缩细线条、使用虚线。
- 绘制均值和阴影置信区间。对每一步计算样本均值和样本标准差。可以使用区间 $\mu\pm1.96\,\sigma/\sqrt n$，其中 $n$ 是种子数。
- 绘制均值以及每一步的最小值和最大值。

#### 题目 `grpo_experiments_standard_on_policy` · 用 GRPO 提升 OLMo-2-0425-1B 在 GSM8K 上的表现（2 B200 GPU 小时，10 分）

**（a）** 编写脚本，给定模型名、提示、训练集文件路径、验证集文件路径、采样超参数和训练超参数，运行 GRPO 训练循环。脚本先初始化 vLLM 服务器、W&B 日志、数据集、模型和优化器。然后在训练循环中反复执行：与 vLLM 服务器同步权重，生成训练轨迹，在训练批次上做策略梯度更新，并定期评估验证集表现、记录生成结果。

**提交内容**　一个在 GSM8K 任务上对 OLMo-2-0425-1B 运行标准同策略 GRPO 的脚本。

**（b）** 运行脚本约 50 步，确认验证奖励在提高，且随训练能看到合理的采样轨迹。奖励从接近零开始很正常。不同随机种子下，可能要过几步才会采到非零奖励的轨迹，模型才开始进步。

**提交内容**　使你确信脚本正确的证据，例如逐步提升的验证奖励或看起来合理的采样轨迹。

**（c）** 确信脚本正确后，用上述超参数和 4 个随机种子，在 GSM8K 上训练 OLMo-2-0425-1B。使用零样本 `r1_zero` 提示。代码正确时，应当看到验证奖励随训练提高。

记录以下指标并绘制随时间变化的曲线，同时体现各次运行间的方差，例如绘制运行间的均值和标准差，或最小值和最大值。

- 损失。
- 梯度范数。
- 词元熵。
- 训练奖励，包括总奖励和格式奖励。
- 验证奖励，包括总奖励和格式奖励。
- 验证集平均回复长度。
- 你认为对调试有帮助的其他指标。

也请定期记录并观察采样轨迹。训练是否改善了回复？

**提交内容**　几句话的分析和每个指标的图，说明哪些变化发生在训练过程中，以及不同运行间的变化幅度。

**提交内容**　若干训练前后的模型采样轨迹示例。

**提交内容**　一套使不同随机种子的最终验证准确率达到平均至少 **25%** 的流程。

有了能工作的脚本，就可以开始调整超参数和做消融实验。首先调整学习率，它通常是对训练影响最大的超参数。

#### 题目 `grpo_learning_rate` · 调整学习率（4 B200 GPU 小时，3 分）

从推荐超参数出发，对学习率做扫描，至少测试一个低于推荐默认值、一个高于推荐默认值的学习率。报告最终验证奖励。如果优化器发散，请注明。根据上一题观察到的波动大小，决定每组训练运行使用多少个随机种子。之后可以使用自己调出的学习率。

**提交内容**　最终验证奖励随学习率变化的图，配上几句话的分析。

提示是影响强化学习动态的另一个因素。强化学习会提高某些模型采样轨迹的权重，而提示会决定模型训练时探索哪些轨迹。下面考察提示选择的作用。

#### 题目 `grpo_prompt_ablation` · 提示消融（4 B200 GPU 小时，3 分）

用几个随机种子，分别以 `question_only` 和 `r1_zero_three_shot` 提示运行 GRPO 脚本。与上面的零样本 `r1_zero` 结果相比，这两种提示表现如何？哪些提示取得了最高的平均奖励和最低的方差？记录的其他指标有没有系统性的差异？根据不同运行之间的波动，你对这些发现有多大把握？

**提交内容**　分析，以及支持分析中所引用指标的图。

## 5 强化学习算法变体

GRPO 是语言模型强化学习的常用选择，但已有多篇论文对其中的算法选择提出了异议。本节将了解这些选择背后的一些理论论证，并用对照实验考察哪种算法在本作业的模型与数据集组合上表现最好。本节讨论同策略设置，下一节讨论异策略算法。

### 5.1 Dr. GRPO

推导 GRPO 时，有两项选择使 GRPO 策略梯度估计量的期望不再是目标梯度 $\nabla_\theta J_\theta$，其中 $J_\theta$ 是模型的期望奖励。这两项选择是用标准差做优势归一化，以及做序列长度归一化。第一项消融采用 Dr. GRPO 论文 [Z. Liu 等，2025] 提出的方法，撤销这两项选择：去掉标准差归一化，并用一个常数除总损失，取代先按各序列长度分别归一化的做法。记归一化常数为 $Z$，Dr. GRPO 的梯度估计量为

$$
\hat g\leftarrow\frac1Z\sum_{i=1}^B\sum_{j=1}^G
\sum_{t=1}^{\operatorname{len}(y^{(i,j)})}
(r(y^{(i,j)}\mid x^{(i)})-\mu_i)
\nabla_\theta\log\pi_\theta(y_t^{(i,j)}\mid x^{(i)},y_{<t}^{(i,j)}).
\tag{33}
$$

$Z$ 通常设为训练批大小乘以最大生成长度，即 $Z=BGL$，其中 $L$ 是最大生成长度，本作业为 512。

#### 题目 `think_about_length_normalization` · 思考长度归一化（1 分）

在运行实验之前，思考用每条序列的长度分别归一化，与用同一个常数归一化所有序列之间的区别。两种方法各有什么优缺点？有没有某些具体设置或例子，能体现其中一种方法更合适？

**提交内容**　几句话的讨论。

#### 题目 `compute_group_normalized_rewards_drgrpo` · Dr. GRPO 的组内归一化（0.5 分）

**提交内容**　更新 `compute_group_normalized_rewards`，使其支持 `advantage_normalizer = "none"`。Dr. GRPO 使用 `baseline = "mean"`，本题还要添加对 `baseline = "none"` 的支持。

实现适配器 `adapters.run_compute_group_normalized_rewards`，然后执行 `uv run pytest -k compute_group_normalized_rewards_drgrpo`，确认通过测试。

#### 题目 `aggregate_loss_across_microbatch_constant` · Dr. GRPO 的损失汇总（0.5 分）

**提交内容**　更新 `aggregate_loss_across_microbatch`，使其支持 `loss_normalization = "constant"`。

实现适配器 `adapters.run_aggregate_loss_across_microbatch`，然后执行 `uv run pytest -k test_aggregate_loss_across_microbatch_constant`，确认通过测试。

### 5.2 拒绝采样微调

接下来考察一种简单得多的算法，通常称为“拒绝采样微调”（rejection fine tuning，RFT）或“专家迭代”（expert iteration，EI）。该算法采样若干轨迹，保留其中正确的，再用这些正确轨迹做监督微调，也就是最小化下一词预测的对数损失。具体来说，RFT 梯度为

$$
\hat g\leftarrow\nabla_\theta\left[
\frac1Z\sum_{i=1}^B\sum_{j=1}^G
\mathbf 1\{r(y^{(i,j)}\mid x^{(i)})=1\}
\sum_{t=1}^{\operatorname{len}(y^{(i,j)})}
\log\pi_\theta(y_t^{(i,j)}\mid x^{(i)},y_{<t}^{(i,j)})
\right].
\tag{34}
$$

这里的 $Z$ 与 Dr. GRPO 一样，是一个归一化常数。指示函数 $\mathbf1\{r(y^{(i,j)}\mid x^{(i)})=1\}$ 只保留正确回复。下一题将考察 RFT 梯度是否确实是策略梯度，即它是否确实优化期望奖励 $J_\theta$，以及它与 GRPO 有何关系。与前面一样，实现成 PyTorch 损失时，返回目标的相反数，以便通过最小化损失做梯度上升。

#### 题目 `think_about_rft` · 思考 RFT（2 分）

回顾使用常数归一化的 RFT 目标。

$$
J_\theta=\frac1Z\sum_x\sum_{j=1}^G
\mathbf1\{r(y^{(j)}\mid x)=1\}\log\pi_\theta(y^{(j)}\mid x).
\tag{35}
$$

其中 $x$ 是提示，每个 $y^{(j)}$ 是一条回复，$y^{(j)}\overset{\mathrm{iid}}{\sim}\pi_\theta(\cdot\mid x)$。$G$ 是从策略采样的生成数量，$Z$ 是归一化常数，$r$ 是奖励函数。RFT 梯度为 $\nabla_\theta J_\theta$。

作为对照，同策略 Dr. GRPO（即使用常数归一化且不做标准差归一化的 GRPO）的策略梯度估计量为

$$
\frac1Z\sum_x\sum_{j=1}^G(r(y^{(j)}\mid x)-\mu)
\nabla_\theta\log\pi_\theta(y^{(j)}\mid x).
\tag{36}
$$

其中 $\mu=\frac1G\sum_{j=1}^G r(y^{(j)}\mid x)$ 表示组均值。假设奖励函数 $r$ 是二值的，请比较这两个目标。它们的期望相同吗？你预计哪个方差更低？直观上，有没有一些场景会让你更偏向其中一种？

**提交内容**　几句话的讨论。

### 5.3 MaxRL

最后考察近期提出的最大似然强化学习，即 Maximum Likelihood Reinforcement Learning（MaxRL）[F. Tajwar 等，2026]。GRPO 用组内标准差对优势做归一化，Dr. GRPO 不做优势归一化，MaxRL 提议除以组均值。得到的梯度估计量为

$$
\hat g\leftarrow\frac1Z\sum_{i=1}^B\sum_{j=1}^G
\sum_{t=1}^{\operatorname{len}(y^{(i,j)})}
\frac{r(y^{(i,j)}\mid x^{(i)})-\mu_i}{\mu_i}
\nabla_\theta\log\pi_\theta(y_t^{(i,j)}\mid x^{(i)},y_{<t}^{(i,j)}).
\tag{37}
$$

原 MaxRL 论文除以批次中的词元总数 $\sum_{i=1}^B\sum_{j=1}^G\operatorname{len}(y^{(i,j)})$，所以分母随批次而变化。本次作业统一使用归一化常数 $Z$，使对比方案之间的变量更少，从而更容易单独考察用 $\mu_i$ 代替 $\operatorname{std}_i$ 做归一化的效果。

下一题将用基础数学分析不同优势归一化项的影响。直观上，除以平均奖励 $\mu_i$ 会给更难的提示更高的平均权重，因为难题的 $\mu_i$ 往往低于简单题。可以把这个直觉形式化为重新加权的期望奖励。

$$
J_{\theta,w}=\mathbb E_{x\sim\rho}\left[
w(x,\operatorname{stopgrad}(\pi_\theta))\,
\mathbb E_{y\sim\pi_\theta} r(y\mid x)
\right].
\tag{38}
$$

其中 $w(x,\operatorname{stopgrad}(\pi_\theta))$ 对提示 $x$ 重新加权，例如根据 $\eta(x)=\mathbb E_{y\sim\pi_\theta}r(y\mid x)$ 加权，即用当前策略在 $x$ 上的期望奖励衡量题目难度。$\operatorname{stopgrad}$ 表示不通过重加权函数求梯度。下一题将推导此前各个优势归一化项所产生的难度重加权。

#### 题目 `derive_difficulty_reweightings` · 推导不同优势归一化项产生的难度重加权（6 分）

回顾在提示上汇总的标准策略梯度。

$$
\nabla_\theta J_\theta
=\nabla_\theta\mathbb E_{x\sim\rho}\left[
\mathbb E_{y\sim\pi_\theta}r(y\mid x)
\right].
\tag{39}
$$

其中，$\rho$ 是提示 $x$ 的分布，$\pi_\theta$ 是策略，$r(y\mid x)$ 表示 $y$ 是否正确回答了 $x$。本题推导各 GRPO 变体所优化的代理目标，其梯度具有如下形式。

$$
\nabla_\theta J_{\theta,w}
=\nabla_\theta\mathbb E_{x\sim\rho}\left[
w(x,\operatorname{stopgrad}(\pi_\theta))\,
\mathbb E_{y\sim\pi_\theta}r(y\mid x)
\right].
\tag{40}
$$

其中，$w$ 是提示的某个重加权函数，求导不经过 $w$。

**（a）** 回顾 Dr. GRPO 的策略梯度估计量。

$$
\mathbb E_{x\sim\rho}\left[
\frac1Z\sum_{j=1}^G(r(y^{(j)}\mid x)-\mu)
\nabla_\theta\log\pi_\theta(y^{(j)}\mid x)
\right].
\tag{41}
$$

这里 $\mu=\frac1G\sum_{j=1}^G r(y^{(j)}\mid x)$ 是组均值。将归一化常数设为 $Z=G$，令组大小 $G\to\infty$。对于哪个重加权函数 $w$，这一估计量等价于优化代理目标 $J_{\theta,w}$？

**提交内容**　用题目中的一部分参数表示的式子，以及几句话的论证。

**（b）** 假设使用常数归一化，GRPO 估计量与 Dr. GRPO 的区别是还要除以标准差。

$$
\mathbb E_{x\sim\rho}\left[
\frac1Z\sum_{j=1}^G
\frac{r(y^{(j)}\mid x)-\mu}{\operatorname{std}}
\nabla_\theta\log\pi_\theta(y^{(j)}\mid x)
\right].
\tag{42}
$$

其中 $\operatorname{std}$ 表示组内标准差。将归一化常数设为 $Z=G$，令组大小 $G\to\infty$。对于哪个重加权函数 $w$，这一估计量等价于优化代理目标 $J_{\theta,w}$？

**提交内容**　用题目中的一部分参数表示的式子，以及几句话的论证。

**（c）** MaxRL 除以组均值。

$$
\mathbb E_{x\sim\rho}\left[
\frac1Z\sum_{j=1}^G
\frac{r(y^{(j)}\mid x)-\mu}{\mu}
\nabla_\theta\log\pi_\theta(y^{(j)}\mid x)
\right].
\tag{43}
$$

将归一化常数设为 $Z=G$，令组大小 $G\to\infty$。对于哪个重加权函数 $w$，这一估计量等价于优化代理目标 $J_{\theta,w}$？

**提交内容**　用题目中的一部分参数表示的式子，以及几句话的论证。

#### 题目 `think_about_advantage_normalization` · 思考优势归一化（2 分）

运行任何实验之前，思考用组内标准差、组均值归一化组内优势，以及不做优势归一化这三种做法的区别。各有什么优缺点？有没有某些具体设置或例子，能体现其中一种方法更合适？

**提交内容**　几句话的讨论。

#### 题目 `compute_group_normalized_rewards_maxrl` · MaxRL 的组内归一化（0.5 分）

**提交内容**　更新 `compute_group_normalized_rewards`，使其支持 `advantage_normalizer = "mean"`。与 `advantage_normalizer = "std"` 的情况一样，请在归一化的分母上加 `advantage_eps`，避免除以零。

实现适配器 `adapters.run_compute_group_normalized_rewards`，然后执行 `uv run pytest -k compute_group_normalized_rewards_maxrl`，确认通过测试。

### 5.4 实验

现在可以通过实验探索这些策略梯度估计量了。首先修改 `grpo_train_step`，使其支持以上已实现各组件的变体。具体设置如下。

| 变体 | `baseline` | `advantage_normalizer` | `loss_normalization` |
| --- | --- | --- | --- |
| `GRPO_constant` | `"mean"` | `"std"` | `"constant"` |
| `Dr_GRPO` | `"mean"` | `"none"` | `"constant"` |
| `RFT` | `"none"` | `"none"` | `"constant"` |
| MaxRL（使用常数归一化） | `"mean"` | `"mean"` | `"constant"` |

计算出每条序列的归一化优势后，可以跳过优势为零的序列来加速训练，因为这些序列对梯度的贡献为零。本作业使用二值奖励，所以以下两种情况下序列优势为零。

- 当 `baseline = "mean"` 时，如果一组所有序列的奖励都相同，该组序列的优势均为零。
- 当 `baseline = "none"` 时，奖励为零的序列优势为零。

剔除零优势序列后，可以按相同倍数减少 `gradient_accumulation_steps`，保持 `microbatch_size` 不变。例如，如果一半序列的优势为零，可以累积 $k/2$ 步梯度。对 RFT 而言，这个优化尤其有用，因为 RFT 会遇到很多零奖励序列。请仔细检查数学和实现，确保剔除序列前后计算的梯度相同。

#### 题目 `grpo_train_step_variants_on_policy` · GRPO 训练步骤的同策略变体（2.5 分）

**提交内容**　更新 `grpo_train_step`，使其支持全部同策略变体，仍然使用 `importance_reweighting_method = "none"`。这些选项包括 `baseline: Literal["mean", "none"]`、`advantage_normalizer: Literal["std", "none", "mean"]` 和 `loss_normalization: Literal["sequence", "constant"]`。为加速训练，该函数应避免把优势为零的序列送入模型。

当 `baseline = "none"` 时，错误样本的奖励为零，在损失中也获得零权重，所以不必把它们送入模型。可以据此调整实现，加速训练。

实现适配器 `adapters.run_grpo_train_step`，然后执行 `uv run pytest -k test_grpo_train_step_variants_on_policy`，确认通过测试。

训练步骤实现后，就可以运行实验，观察各种方法的表现，并比较它们能否超越标准 GRPO。请沿用此前运行的超参数，使结果可比较。

**关于调整超参数**　如果目标是判断某种方法是否优于另一种，最严谨的实验方法是分别为每种方法调整超参数。不过调参成本高，本作业可用的算力有限。另一种成本较低的做法是先为基线调参，再把调出的超参数用于新方法。例如，本作业先在标准 GRPO 上调学习率，再把该学习率用于后续实验。如果新方法优于基线，仍可以说它更好，因为使用未针对它优化的学习率所取得的表现，可以看作其充分调参后表现的下界。如果新方法表现更差，因为没有专门为它调参，就无法据此认定它比基线差。

#### 题目 `grpo_experiments_variants_on_policy` · 比较不同强化学习算法的表现（8 B200 GPU 小时，10 分）

固定标准 GRPO 训练运行中的超参数，包括你选定的学习率。运行以下各变体，每个变体用 **4 个随机种子**，并使用零样本 `r1_zero` 提示。

- `GRPO_constant`：标准 GRPO，但汇总损失时使用常数归一化。
- `Dr_GRPO`：`GRPO_constant`，将 `advantage_normalizer` 设为 `"none"`。
- `RFT`：`GRPO_constant`，将 `advantage_normalizer` 和 `baseline` 都设为 `"none"`。训练时可跳过错误样本，加快训练。
- `MaxRL`：`GRPO_constant`，将 `advantage_normalizer` 设为 `"mean"`。原 MaxRL 实现用每个微批次的词元数归一化损失，本作业使用常数归一化。

与之前的标准 GRPO 运行相比，这些方法表现如何？哪些方法平均表现最好，哪些方法方差最低？有哪些方法可能从进一步调参中获益？根据不同运行之间的波动，你对这些结论有多大把握？

**提交内容**　分析，以及支持分析中所引用指标的图。

## 6 异策略强化学习

此前的实验和算法完全采用同策略设置。每个梯度估计量都使用直接从待更新模型采出来的样本，即每个推理批次做一次训练更新，训练批大小等于推理批大小。本节探索异策略强化学习，对每个推理批次做多次训练更新。它有望加快训练，但可能会增加不稳定性和算法复杂度。

### 6.1 重要性重加权

在基本的策略梯度方法中，先采样一批回复，再在这一批上执行一次大批次梯度更新。将这批回复拆成多个小批次、每个小批次各执行一次训练更新，有可能加快训练。这种方法叫“异策略强化学习”。此前每个推理批次只更新一次的方法叫“同策略强化学习”。

“异策略”这个名字来自这样一个事实：第一次小批次更新后，当前策略就与推理时使用的策略不同了。此时样本是“异策略”样本，也就是由旧策略产生的样本，而我们想计算的是当前策略的梯度。记推理策略为 $\pi_0$、当前策略为 $\pi_\theta$，则

$$
\mathbb E_{x\sim\rho}\mathbb E_{y\sim\pi_0(y\mid x)}
[r(y\mid x)\nabla_\theta\log\pi_\theta(y\mid x)]
\ne
\mathbb E_{x\sim\rho}\mathbb E_{y\sim\pi_\theta(y\mid x)}
[r(y\mid x)\nabla_\theta\log\pi_\theta(y\mid x)].
\tag{44}
$$

左边是“朴素”异策略估计量。它把回复 $y$ 当作来自当前策略，照搬同策略下的梯度计算步骤。式子表明，这个朴素估计量的期望有偏差。

一种校正方法是重要性重加权。得到如下估计量。

$$
\mathbb E_{x\sim\rho}\mathbb E_{y\sim\pi_0(y\mid x)}
\left[
\frac{\pi_\theta(y\mid x)}{\pi_0(y\mid x)}
r(y\mid x)\nabla_\theta\log\pi_\theta(y\mid x)
\right].
\tag{45}
$$

这里施加了重要性权重 $\pi_\theta(y\mid x)/\pi_0(y\mid x)$。这些权重提高在当前策略 $\pi_\theta$ 下仍然相关的 $y$ 的权重，降低 $\pi_\theta(y\mid x)$ 较低的过时样本的权重。可以看出，修改后的表达式具有正确的期望。

$$
\mathbb E_{x\sim\rho}\mathbb E_{y\sim\pi_0(y\mid x)}
\left[
\frac{\pi_\theta(y\mid x)}{\pi_0(y\mid x)}
r(y\mid x)\nabla_\theta\log\pi_\theta(y\mid x)
\right]
=
\mathbb E_{x\sim\rho}\mathbb E_{y\sim\pi_\theta(y\mid x)}
[r(y\mid x)\nabla_\theta\log\pi_\theta(y\mid x)].
\tag{46}
$$

代价是重要性重加权会增大估计量的方差。如果重要性权重 $\pi_\theta(y\mid x)/\pi_0(y\mid x)$ 可以大到 $C$，方差也可能增大 $C$ 倍。直接这样做不适用于语言模型，因为重要性权重是 $\operatorname{len}(y)$ 项的乘积，随回复长度呈指数变化。

$$
\frac{\pi_\theta(y\mid x)}{\pi_0(y\mid x)}
=\prod_{t=1}^{\operatorname{len}(y)}
\frac{\pi_\theta(y_t\mid x,y_{<t})}{\pi_0(y_t\mid x,y_{<t})}.
\tag{47}
$$

不加权的朴素异策略估计量有高偏差，但不会引入重加权带来的额外方差。上述重加权估计量无偏，但方差高。接下来介绍的方法会处于两者之间，使用各种启发式方法在偏差与方差之间取舍。

### 6.2 PPO／GRPO 风格的重要性重加权与裁剪

#### 6.2.1 词元级重加权

标准做法由 PPO [J. Schulman 等，2017] 首先提出，GRPO [Z. Shao 等，2024] 也采用了这一做法，即按词元做重要性重加权。得到如下“不裁剪的词元级重加权”估计量。

$$
\mathbb E_{x\sim\rho}\mathbb E_{y\sim\pi_0(y\mid x)}
\left[
r(y\mid x)\sum_{t=1}^{\operatorname{len}(y)}
\frac{\pi_\theta(y_t\mid x,y_{<t})}{\pi_0(y_t\mid x,y_{<t})}
\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})
\right].
\tag{48}
$$

它与上面从原则出发得到的序列级估计量不同。后者按时间步展开可写成

$$
\mathbb E_{x\sim\rho}\mathbb E_{y\sim\pi_0(y\mid x)}
\left[
r(y\mid x)\left(\prod_{t=1}^{\operatorname{len}(y)}
\frac{\pi_\theta(y_t\mid x,y_{<t})}{\pi_0(y_t\mid x,y_{<t})}\right)
\sum_{t=1}^{\operatorname{len}(y)}
\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})
\right].
\tag{49}
$$

词元级重加权项不再随 $\operatorname{len}(y)$ 呈指数变化，因此大幅降低了方差。

与之前一样，为了更好地理解这个估计量，我们推导它所优化的代理目标 [T. Degris 等，2013]。具体来说，令 $\tilde\pi_t$ 表示这样一个代理策略：第 $t$ 步从 $\pi_\theta$ 采样，其余时间步都从旧策略 $\pi_0$ 采样。

$$
\tilde\pi_t(y\mid x)=
\left(\prod_{s=1}^{t-1}\pi_0(y_s\mid x,y_{<s})\right)
\pi_\theta(y_t\mid x,y_{<t})
\left(\prod_{s=t+1}^{\operatorname{len}(y)}\pi_0(y_s\mid x,y_{<s})\right).
\tag{50}
$$

若假设回复都具有相同长度 $L$，词元级重加权优化的是各个 $\tilde\pi_t$ 下的期望奖励之和。

$$
J_\theta^{\mathrm{token}}
=\mathbb E_x\left[\sum_{t=1}^L
\mathbb E_{y\sim\tilde\pi_t(y\mid x)}[r(y\mid x)]
\right].
\tag{51}
$$

用重要性重加权项重写代理目标，直接得到

$$
\nabla_\theta J_\theta^{\mathrm{token}}
=\nabla_\theta\mathbb E_x\left[\sum_{t=1}^L
\mathbb E_{y\sim\tilde\pi_t(y\mid x)}[r(y\mid x)]
\right]
\tag{52}
$$

$$
=\nabla_\theta\mathbb E_x\left[\sum_{t=1}^L
\mathbb E_{y\sim\pi_0(y\mid x)}\left[
\frac{\pi_\theta(y_t\mid x,y_{<t})}{\pi_0(y_t\mid x,y_{<t})}
r(y\mid x)\right]\right]
\tag{53}
$$

$$
=\mathbb E_x\left[\mathbb E_{y\sim\pi_0(y\mid x)}\left[
\sum_{t=1}^L
\frac{\pi_\theta(y_t\mid x,y_{<t})}{\pi_0(y_t\mid x,y_{<t})}
r(y\mid x)\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})
\right]\right].
\tag{54}
$$

最后一步用的是本作业反复使用的对数导数技巧。

这个代理目标直观地说明了词元级重加权引入的偏差。第一，对于第 $t$ 项，前缀 $y_{<t}$ 从 $\pi_0$ 采样，所以可能无法代表当前模型 $\pi_\theta$ 下的前缀。第二，从当前策略 $\pi_\theta$ 采样词元 $y_t$ 之后，后缀 $y_{>t}$ 仍从 $\pi_0$ 采样。因此，当目标评估动作 $y_t$ 对后续步骤的影响时，依据的是旧策略 $\pi_0$ 的行为。序列级重加权对前缀和后缀都正确加权，因而能校正这两种偏差，代价是方差增加。直观来说，$\pi_\theta$ 偏离 $\pi_0$ 越远，这些偏差就越严重。

##### 题目 `derive_surrogate_objectives` · 推导重要性重加权方法的代理目标（2 分）

上面看到，词元级重要性重加权优化的是代理策略下的期望奖励，该代理策略仅在一个位置使用当前策略采样。现在考虑一种“成对”重要性重加权方法，其策略梯度估计量为

$$
\begin{aligned}
\sum_{t=1}^{L/2}
&\frac{\pi_\theta(y_{2t-1}\mid x,y_{<2t-1})\pi_\theta(y_{2t}\mid x,y_{<2t})}
{\pi_0(y_{2t-1}\mid x,y_{<2t-1})\pi_0(y_{2t}\mid x,y_{<2t})}
r(y\mid x)\\
&\quad{}\cdot\nabla_\theta\left[
\log\bigl(\pi_\theta(y_{2t-1}\mid x,y_{<2t-1})\pi_\theta(y_{2t}\mid x,y_{<2t})\bigr)
\right].
\end{aligned}
\tag{55}
$$

其中 $\pi_\theta$ 是当前策略，$\pi_0$ 是较早的采样策略，且 $y\sim\pi_0(y\mid x)$。这个估计量优化的代理目标是什么？

**提交内容**　用题目中的一部分参数表示的式子，以及推导过程。

#### 6.2.2 裁剪

除了词元级重加权，PPO 和 GRPO 引入的另一种启发式方法是裁剪重要性权重。如前所述，$\pi_\theta$ 偏离 $\pi_0$ 越远，重要性重加权的方差就越大。代理目标也表明，词元级重加权的偏差会加剧。因此，为了使异策略强化学习保持稳定，需要让 $\pi_\theta$ 与 $\pi_0$ 保持接近。

最简单的做法是减少每个推理批次的训练更新次数，但某些推理批次也许能支持更多步更新。为了充分发挥算法的性能，我们希望在推理批次允许的范围内尽量多地更新。一类方法会裁剪重要性权重过大或过小的项。

近期论文对裁剪的实现细节有不同意见，本作业将实现 PPO 提出的裁剪方法。这一方法被 GRPO 沿用，也是目前较常见的做法。首先，将词元级重加权和标准 GRPO 目标结合，得到如下目标。

$$
J_\theta^{\mathrm{GRPO\text{-}off\text{-}policy\text{-}noclip}}
=\frac1{BG}\sum_{i=1}^B\sum_{j=1}^G
\frac1{\operatorname{len}(y^{(i,j)})}
\frac{r(y^{(i,j)}\mid x^{(i)})-\mu_i}{\operatorname{std}_i}
\sum_{t=1}^{\operatorname{len}(y^{(i,j)})}
\frac{\pi_\theta(y_t\mid x,y_{<t})}{\pi_0(y_t\mid x,y_{<t})}.
\tag{56}
$$

样本从旧推理策略 $\pi_0$ 中抽取。你可以验证，对这个目标求导，得到的是前面推导出的逐词元重加权策略梯度估计量，同时加入了 GRPO 的优势和序列归一化。

现在可以加入裁剪。记 $A^{(i,j)}=(r(y^{(i,j)}\mid x^{(i)})-\mu_i)/\operatorname{std}_i$ 为提示 $i$ 的第 $j$ 条回复的优势，记 $w_t^{(i,j)}=\pi_\theta(y_t\mid x,y_{<t})/\pi_0(y_t\mid x,y_{<t})$ 为第 $t$ 项重要性权重，裁剪后的目标为

$$
J_\theta^{\mathrm{GRPO\text{-}off\text{-}policy\text{-}clip}}
=\frac1{BG}\sum_{i=1}^B\sum_{j=1}^G
\frac1{\operatorname{len}(y^{(i,j)})}
\sum_{t=1}^{\operatorname{len}(y^{(i,j)})}
\min\bigl(A^{(i,j)}w_t^{(i,j)},
A^{(i,j)}\operatorname{clip}(w_t^{(i,j)},[1-\varepsilon,1+\varepsilon])\bigr).
\tag{57}
$$

其中 $\operatorname{clip}(w,[1-\varepsilon,1+\varepsilon])=\min(\max(w,1-\varepsilon),1+\varepsilon)$ 把重要性权重限制到 $[1-\varepsilon,1+\varepsilon]$。这一目标可以写成稍直观一些的形式 [J. Achiam，2018]。

$$
J_\theta^{\mathrm{GRPO\text{-}off\text{-}policy\text{-}clip}}
=\frac1{BG}\sum_{i=1}^B\sum_{j=1}^G
\frac1{\operatorname{len}(y^{(i,j)})}
\sum_{t=1}^{\operatorname{len}(y^{(i,j)})}
\begin{cases}
\min(w_t^{(i,j)},1+\varepsilon)A^{(i,j)} & A^{(i,j)}\ge0,\\
\max(w_t^{(i,j)},1-\varepsilon)A^{(i,j)} & A^{(i,j)}<0.
\end{cases}
\tag{58}
$$

在这个目标下，模型会提高正优势动作的概率，直到其概率达到旧策略的 $1+\varepsilon$ 倍。此时 $\min$ 取常数分支 $1+\varepsilon$，求导得到零梯度。负优势动作也类似，模型会降低该动作的概率，直到其概率为旧策略的 $1-\varepsilon$ 倍，此后该动作的梯度为零。因此，求导得到以下策略梯度估计量。

$$
\nabla_\theta J_\theta^{\mathrm{GRPO\text{-}off\text{-}policy\text{-}clip}}
=\frac1{BG}\sum_{i=1}^B\sum_{j=1}^G
\frac1{\operatorname{len}(y^{(i,j)})}
\sum_{t=1}^{\operatorname{len}(y^{(i,j)})}
\operatorname{mask}_t^{(i,j)}w_t^{(i,j)}A^{(i,j)}
\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t}).
\tag{59}
$$

掩码函数为

$$
\operatorname{mask}_t^{(i,j)}
=\begin{cases}
\mathbf1\{w_t^{(i,j)}<1+\varepsilon\} & A^{(i,j)}\ge0,\\
\mathbf1\{w_t^{(i,j)}>1-\varepsilon\} & A^{(i,j)}<0.
\end{cases}
\tag{60}
$$

它屏蔽正优势下过大的重要性权重和负优势下过小的重要性权重。

现在有了在损失函数中实现 `importance_reweighting_method = "noclip"` 和 `importance_reweighting_method = "grpo"` 所需的数学。这两种设置分别对应 $J_\theta^{\mathrm{GRPO\text{-}off\text{-}policy\text{-}noclip}}$ 和 $J_\theta^{\mathrm{GRPO\text{-}off\text{-}policy\text{-}clip}}$。跟同策略情况一样，损失应返回目标的相反数，以便通过梯度下降执行预期的梯度上升更新。

##### 题目 `compute_policy_gradient_loss_off_policy` · 带词元级重加权的异策略梯度（1 分）

**提交内容**　更新 `compute_policy_gradient_loss`，使其支持 `importance_reweighting_method = "noclip"` 或 `"grpo"`。这些设置用到参数 `old_log_probs` 和 `cliprange`。`old_log_probs` 是生成采样轨迹的模型赋予每个词元的对数概率，需要在训练脚本里添加几行代码来计算。`cliprange` 对应裁剪强度参数 $\varepsilon$。

实现适配器 `adapters.run_compute_policy_gradient_loss`，然后执行 `uv run pytest -k test_compute_policy_gradient_loss_off_policy`，确认通过测试。

**说明**　PPO 引入裁剪是为了避免当前策略偏离旧策略太远。裁剪也可以看作降低重要性重加权估计量方差的方法，因为它压低了过大的重要性权重。如果我们愿意让更新更激进，且不太担心偏离旧策略，可以采用一种更直接的方差控制方法，在梯度估计量中直接给重要性权重设上界。

$$
\hat g\leftarrow\frac1{BG}\sum_{i=1}^B\sum_{j=1}^G
\frac1{\operatorname{len}(y^{(i,j)})}
\sum_{t=1}^{\operatorname{len}(y^{(i,j)})}
\min(w_t^{(i,j)},1+\varepsilon)A^{(i,j)}
\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t}).
\tag{61}
$$

这里对权重提高到超过 $1+\varepsilon$ 倍的动作仍计算非零梯度。CISPO [MiniMax 等，2025] 提出了这种更简单的裁剪方法。CISPO 还按每组词元数归一化，这里为简便写的是按序列长度归一化的形式。可以选做 CISPO，并将它与其他裁剪方法比较。

### 6.3 GSPO

如前所述，词元级重加权没有对前缀和后缀重加权，因此具有偏差。GSPO 论文 [C. Zheng 等，2025] 的作者发现 GRPO 不稳定，并主张做序列级重加权。序列级重要性权重是 $L$ 项的乘积，他们对这个乘积取 $1/L$ 次方来缓解问题，即用整条序列上重要性权重的几何平均数做重加权。所得目标为

$$
J_\theta^{\mathrm{GRPO\text{-}off\text{-}policy\text{-}gspo}}
=\frac1{BG}\sum_{i=1}^B\sum_{j=1}^G
\min\bigl(A^{(i,j)}s^{(i,j)},
A^{(i,j)}\operatorname{clip}(s^{(i,j)},[1-\varepsilon,1+\varepsilon])\bigr).
\tag{62}
$$

其中序列级重要性权重 $s^{(i,j)}$ 为各时间步共享。

$$
s^{(i,j)}=
\left(\prod_{t=1}^{\operatorname{len}(y^{(i,j)})}
\frac{\pi_\theta(y_t\mid x,y_{<t})}{\pi_0(y_t\mid x,y_{<t})}
\right)^{1/\operatorname{len}(y^{(i,j)})}.
\tag{63}
$$

若去掉 $1/\operatorname{len}(y^{(i,j)})$ 次方和裁剪，该目标就变成序列级重要性重加权的策略梯度损失。取几何平均和裁剪能降低方差，代价是引入偏差。另一个细节是，由于计算几何平均时的指数，求梯度会自然得到序列长度归一化。为简洁起见，下式略去裁剪。

$$
\nabla_\theta J_\theta^{\mathrm{GRPO\text{-}off\text{-}policy\text{-}gspo}}
=\frac1{BG}\sum_{i=1}^B\sum_{j=1}^G A^{(i,j)}\nabla_\theta s^{(i,j)}
\tag{64}
$$

$$
=\frac1{BG}\sum_{i=1}^B\sum_{j=1}^G
A^{(i,j)}s^{(i,j)}\frac1{\operatorname{len}(y^{(i,j)})}
\sum_{t=1}^{\operatorname{len}(y^{(i,j)})}
\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t}).
\tag{65}
$$

如果你想把 GSPO 用于自己喜欢的、采用常数归一化的强化学习算法（选做），需要改变序列级重要性权重中的指数。

#### 题目 `think_about_importance_reweighting` · 思考重要性重加权（2 分）

考虑三种异策略强化学习中可能采用的重要性重加权策略。（a）不做重要性重加权。（b）PPO／GRPO 风格的带裁剪词元级重要性重加权。（c）GSPO 风格的带裁剪序列级重要性重加权，使用几何平均数。从偏差和方差的取舍来看，各种方法分别位于怎样的位置？你能想到某种方法直观上更合适的场景吗？

**提交内容**　几句话的分析。

下一题实现 GSPO 损失。记得用数值稳定的方法求几何平均数。

#### 题目 `compute_policy_gradient_loss_off_policy_gspo` · 带序列级重加权的异策略梯度（1 分）

**提交内容**　更新 `compute_policy_gradient_loss`，支持 `importance_reweighting_method = "gspo"`。它使用 `old_log_probs` 和 `cliprange`。`old_log_probs` 是生成采样轨迹的模型赋予每个词元的对数概率，需要在训练脚本里添加几行代码来计算。`cliprange` 对应裁剪强度参数 $\varepsilon$。同样，返回目标的相反数，使最小化损失实现梯度上升。

实现适配器 `adapters.run_compute_policy_gradient_loss`，然后执行 `uv run pytest -k test_compute_policy_gradient_loss_off_policy_gspo`，确认通过测试。

### 6.4 实验

现在已有必要的组件，可以更新 `grpo_train_step` 来支持异策略训练。

#### 题目 `grpo_train_step_off_policy` · 异策略 GRPO 训练步骤（2.5 分）

**提交内容**　更新 `grpo_train_step`，支持异策略参数 `importance_reweighting_method`、`old_log_probs`、`cliprange`。现在该函数应支持全部参数选项。

实现适配器 `adapters.run_grpo_train_step`，然后执行 `uv run pytest -k test_grpo_train_step_off_policy`，确认通过测试。

异策略训练是否真的更快？会牺牲多少稳定性？哪种重加权和裁剪方法最好？我们将在下面的实验中探索这些问题。保持其他超参数与此前的强化学习运行一致，将异策略更新倍率设为 32，即每个推理批次执行 32 次训练更新。

```python
rollout_batch_size = 256
train_batch_size = 8
gradient_accumulation_steps = 1
```

默认可以使用下列来自原论文的裁剪范围，即前面推导中的 $\varepsilon$。也可以选择自行调整。

- `offpolicy_clip`：`cliprange = 0.2`。
- `offpolicy_gspo`：`cliprange = 3e-4`。

还需要在训练脚本里添加几行代码来计算 `old_log_probs`，并将它传给重加权损失函数。

#### 题目 `grpo_experiments_off_policy` · 比较不同异策略算法的表现（8 B200 GPU 小时，10 分）

固定标准 GRPO 训练运行中的超参数，包括你选定的学习率。运行以下各变体，每个变体用 **4 个随机种子**，并使用零样本 `r1_zero` 提示。可选用上一节中你最喜欢的强化学习变体作为基础。

- `offpolicy_naive`：把训练批大小降为推理批大小的 $1/32$，即 $256/32=8$。同时将梯度累积步数按相同倍数减少，继续充分利用 GPU。保持 `importance_reweighting_method = "none"`。
- `offpolicy_noclip`：基于 `offpolicy_naive`，设 `importance_reweighting_method = "noclip"`。
- `offpolicy_clip`：基于 `offpolicy_naive`，设 `importance_reweighting_method = "grpo"`。
- `offpolicy_gspo`：基于 `offpolicy_naive`，设 `importance_reweighting_method = "gspo"`。

在此前已记录的指标之外，也要记录裁剪比例。

与此前完全同策略的 GRPO 运行相比，这些方法表现如何？采用异策略对训练稳定性和运行间方差有何影响？两种裁剪方法的裁剪比例有何不同，哪种看起来更稳定？有哪些方法可能从进一步调参中获益？根据不同运行间的波动，你对这些结论有多大把握？

**提交内容**　分析，以及支持分析中所引用指标的图。

## 7 尝试你自己的策略梯度估计量

#### 题目 `try_your_own` · 尝试你自己的策略梯度估计量（10 分）

现在，你已经了解了文献提出的多种策略梯度估计量以及背后的一些理论。接下来请提出自己的方法！可以考虑以下方向。

- 尝试不同的优势估计量，使提示的重加权方式变化。
- 尝试不同的重要性重加权策略。
- 尝试在优势估计量中使用不同的奖励基线。

提出你自己的策略梯度估计量。在同一个强化学习设置下运行它，即在 GSM8K 上训练 OLMo-2-0425-1B，并与已经尝试的基线方法比较。使用多个随机种子、固定问题设置中的参数，使结果可比。请只改动此前方法中的一个因素，即至少存在一种本作业已介绍的方法，你的方案与它恰好相差一项改动。

你提出这项改动的理论依据或直观理由是什么？它的表现是否超过了基线？

**提交内容**　分析，以及支持分析中所引用指标的图。如果数学推导有助于论证你的方案，也可以附上。

## 参考文献

1. J. Li 等，《DataComp-LM：寻找下一代语言模型训练集》（DataComp-LM: In search of the next generation of training sets for language models）。[在线论文](https://arxiv.org/abs/2406.11794)
2. T. OLMo 等，《2 OLMo 2 Furious》。[在线论文](https://arxiv.org/abs/2501.00656)
3. K. Cobbe 等，《训练验证器求解数学应用题》（Training Verifiers to Solve Math Word Problems）。[在线论文](https://arxiv.org/abs/2110.14168)
4. DeepSeek-AI 等，《DeepSeek-R1：用强化学习激发大语言模型的推理能力》（DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning）。[在线论文](https://arxiv.org/abs/2501.12948)
5. W. Kwon 等，《用 PagedAttention 高效管理大语言模型服务的内存》（Efficient Memory Management for Large Language Model Serving with PagedAttention），2023 年。
6. Z. Liu 等，《理解类似 R1-Zero 的训练：批判性视角》（Understanding R1-Zero-Like Training: A Critical Perspective）。[在线论文](https://arxiv.org/abs/2503.20783)
7. OpenAI 等，《OpenAI o1 系统卡》（OpenAI o1 System Card）。[在线文档](https://arxiv.org/abs/2412.16720)
8. Z. Shao 等，《DeepSeekMath：拓展开放语言模型的数学推理极限》（DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models）。[在线论文](https://arxiv.org/abs/2402.03300)
9. J. Achiam，《深度强化学习入门》（Spinning Up in Deep Reinforcement Learning），2018 年。
10. N. Lambert，《基于人类反馈的强化学习》（Reinforcement Learning from Human Feedback）。[在线书籍](https://rlhfbook.com/)
11. R. J. Williams，《用于联结主义强化学习的简单统计梯度跟踪算法》（Simple statistical gradient-following algorithms for connectionist reinforcement learning），《Machine Learning》，第 8 卷第 3–4 期，第 229–256 页，1992 年。[DOI 10.1007/BF00992696](https://doi.org/10.1007/BF00992696)
12. F. Tajwar 等，《最大似然强化学习》（Maximum Likelihood Reinforcement Learning）。[在线论文](https://arxiv.org/abs/2602.02710)
13. J. Schulman、F. Wolski、P. Dhariwal、A. Radford 和 O. Klimov，《近端策略优化算法》（Proximal Policy Optimization Algorithms）。[在线论文](https://arxiv.org/abs/1707.06347)
14. T. Degris、M. White 和 R. S. Sutton，《异策略演员-评论家算法》（Off-Policy Actor-Critic）。[在线论文](https://arxiv.org/abs/1205.4839)
15. J. Achiam，《简化的 PPO-Clip 目标》（Simplified PPO-Clip Objective）。[在线文档](https://drive.google.com/file/d/1PDzn9RPvaXjJFZkGeapMHbHGiWWW20Ey/view)
16. MiniMax 等，《MiniMax-M1：用 Lightning Attention 高效扩展测试时计算》（MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention）。[在线论文](https://arxiv.org/abs/2506.13585)
17. C. Zheng 等，《组序列策略优化》（Group Sequence Policy Optimization）。[在线论文](https://arxiv.org/abs/2507.18071)
