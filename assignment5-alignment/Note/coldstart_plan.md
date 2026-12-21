# 额外实验：用示范答案帮 GRPO 走出冷启动（实现要点）

两个实验都只用 **GSM8K 训练集自带的分步解答**做示范，不需要大模型。对照组是 §4.3 的标准 GRPO（`baseline=mean`、`advantage_normalizer=std`、`loss_normalization=sequence`，lr 1e-5，200 步，r1_zero）。两个实验各自只改一处。

代码由用户写，Claude review。

---

## 0. 两个实验共用：把 GSM8K 解答改写成 r1_zero 格式

GSM8K 的 `answer` 字段长这样：

```
Natalia sold 48/2 = <<48/2=24>>24 clips in May.
Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.
#### 72
```

需要一个函数（比如 `format_reference(solution: str) -> str`），返回的是 **prompt 之后的续写文本**。r1_zero 的 prompt 以 `Assistant: <think>` 结尾，所以续写应该是：

```
 Natalia sold 48/2 = 24 clips in May. Natalia sold 48+24 = 72 clips altogether in April and May. </think> <answer> 72 </answer>
```

要点：
- 用 `rsplit("####", 1)` 分出推理和答案，两边都 `strip()`。
- 用正则 `<<[^>]*>>` 去掉计算器标注。
- 多行用空格连起来，开头留一个空格，和 three-shot 提示里示例的写法保持一致。
- 现在的 `read_dataset`（`scripts/grpo.py:84`）只返回 `(question, 答案数字)`，把解答丢掉了。新写一个函数返回 `(question, 答案数字, 解答)`，或者加个参数，**不要改变原来的返回值**，以免影响已有的代码和测试。
- **一定要验证**：对整个训练集，用 `r1_zero_reward_fn(format_reference(sol), truth)` 打分，正确率应该接近 100%。少数打分失败的（比如答案里带逗号、单位）先打印出来看，打不了满分的就从示范数据里去掉。
- 分词：prompt 和续写**分开**分词再拼接，这和 rollout 的做法一样（prompt_ids + completion token_ids）。可以直接用已有的 `tokenize_prompt_and_output`。续写不加 EOS：vLLM 遇到 `</answer>` 停止，rollout 里也没有 EOS，两边保持一致。

---

## 实验 A：SFT 热启动，然后 GRPO

**流程**：基座模型 →（少量示范数据做 SFT）→ 标准 GRPO 200 步。

**1. 示范数据怎么选**
- GRPO 每个 seed 会用 `random.seed(seed)` 打乱训练集，取前 `n_train=6400` 道题。剩下的约 1073 道 RL 用不到。
- 建议 SFT 就用**这剩下的 1073 道**：和 RL 的题目不重叠，也符合"少量冷启动数据"的说法。因为打乱和 seed 有关，所以每个 seed 要单独做一次 SFT。SFT 很快，只需几分钟。
- 另一种做法是用整个训练集做 SFT，更简单。但这样 RL 阶段的题目模型在 SFT 时已经见过答案，训练奖励会偏高。如果这样做，报告里要写清楚。

**2. SFT 脚本**（建议新建 `scripts/sft.py`）
- 损失：只在续写的 token 上算负对数似然，prompt 部分用 mask 去掉。按 batch 里续写 token 的总数做平均。可以用已有的 `get_response_log_probs` 算对数概率，再乘上 response mask。
- 建议超参数：AdamW，lr 1e-5（可试 2e-5），batch 32 条（用梯度累积），1–2 个 epoch，也就是约 35–70 次更新，前 5% 做 warmup，梯度裁剪 1.0，bf16。
- 保存成 HF 格式（模型和 tokenizer），这样 vLLM 和 GRPO 都能直接加载。
- 记录：每次更新的 loss；SFT 结束后在验证集上评测一次（r1_zero，temperature 1，并且最好再测一次贪心解码）。这个"只做 SFT"的分数是必须有的对照，用来区分 SFT 的贡献和 RL 的贡献。

**3. GRPO 从 SFT 模型出发**
- 不用加新参数：`scripts/grpo.py` 已经有 `--model-id`，HF policy 和 vLLM 都从它加载（第 549、568 行）。SFT 输出目录里同时保存了模型和 tokenizer，直接 `--model-id outputs/sft/sft-seed1` 就行，config 里也会自动记下这个路径。
- `--seed` 必须和做 SFT 时一致，否则"RL 用不到的题"就对不上了。
- 其余超参数和 §4.3 完全一样。GRPO 第 0 步的验证结果，就是"只做 SFT"的成绩（temperature 1）。

**4. 要看的指标**：第 0 步的验证准确率、首次 ≥25% 的步数、曲线平均、最终准确率、训练格式正确率的最低值、回答长度、熵。

---

## 实验 B：引导式 GRPO（全错的组注入一条示范答案）

**规则**：rollout 打分后，如果一组 8 条回答**全部答错**（奖励全是 0），就把其中一条（比如这组的最后一条）换成这道题的示范答案，它的奖励是 1。别的都不变。

**为什么能自动"拿掉"**：模型变强以后，全错的组越来越少，注入次数也自然减少。评测时不注入，所以测出来的就是模型自己的能力。

**1. 在哪里改**（`scripts/grpo.py` 第 612–640 行附近）
- 现在的流程是：`generate_completions` → `pack_prompt_and_output_ids` → `run_rollout_updates`，奖励在 `run_rollout_updates` 内部根据文本算。
- 改成：生成后**先**对每条回答用 `reward_fn` 打一次分，找出全错的组；对这些组，把被替换那条的 `text` 和 `token_ids` 换成示范答案（token ids 用 `tokenizer.encode(续写, add_special_tokens=False)`，截断到 `max_tokens`）；然后再打包，传给 `run_rollout_updates`。它内部会重新打分，示范答案会得到 1。
- 建议把"找出要替换哪些位置"写成一个纯函数，比如 `select_guide_indices(rewards, group_size) -> list[int]`，方便单元测试。
- 加一个开关参数，比如 `--guide-all-wrong`，默认关闭，保证原来的行为完全不变。config 里要记录。

**2. 指标必须用注入前的数据算**
- `reward_mean`、`train/pass@k`、`format_reward_mean`、回答长度这些，都要用**注入前**的原始 rollout 计算，否则会把示范答案的满分混进模型的成绩里。
- 现在 `train/pass@k` 用的是 `run_rollout_updates` 返回的 `raw_rewards`（第 645 行），注入后就会被污染，要改成用注入前的奖励。
- 新增记录：`guide/num_injected`（这一步注入了几条）、`guide/fraction_groups`（全错组的比例）。可以顺便记录示范答案的平均长度。

**3. 预期的数值**（用来检查实现对不对）
- 一组是 [1, 0, 0, 0, 0, 0, 0, 0]，用 `std` 归一化（无偏标准差）：均值 0.125，标准差约 0.354。示范答案的优势约 **+2.47**，另外 7 条各约 **−0.354**。
- 也就是说，示范答案的权重很大，相当于在这条上做了一次加权 SFT。梯度裁剪 1.0 会限制步长。要留意前几步的 `grad_norm`。

**4. 可能的副作用**（报告里可以讨论）
- GSM8K 解答写得很简短，模型可能学成这种简短的写法，回答会变短。
- 示范答案在模型自己的分布下概率很低。这次是同策略设置，不涉及重要性比值。如果以后在异策略设置下用，比值会非常极端，需要裁剪。

---

## 单元测试建议

- `format_reference`：用上面 Natalia 那道题检查输出字符串完全一致；对整个训练集检查打分为 1 的比例 ≥ 99%。
- `select_guide_indices`：全错的组恰好选一条；只要有一条答对的组就不选；group_size 不整除时报错。
- 注入后的 batch：被替换位置的 token_ids 等于示范答案；其他位置不变；注入前后指标（`reward_mean` 等）用的是原始奖励。
- SFT 数据划分：用和 GRPO 相同的 seed 打乱后，SFT 的题目和 GRPO 的前 6400 道题没有重叠。

---

## 跑实验的计划（等充值或有 GPU 后）

- 每次 GRPO 训练在 Colab A100 上约 35–40 分钟，约 6.5 单元。SFT 只需几分钟。
- 建议先各跑一个 seed 试试，**用 seed 1**：标准 GRPO 在 seed 1 上冷启动最慢（第 70 步才达到 25%），最能看出效果。效果好再补 seed 0、2。
- 对照组直接用 §4.3 的标准 GRPO（seed 0 在 Modal 上，seed 1、2 在 A800 上）。如果预算够，最好在同一台机器上重跑对照组。
