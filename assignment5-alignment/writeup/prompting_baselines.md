# Problem (prompting_baselines)：OLMo-2-0425-1B 在 GSM8K 上的 prompting 基线

**设置**：GSM8K 测试集全部 1319 题；vLLM 采样 `temperature=1.0, top_p=1.0, max_tokens=512, seed=0`，每题 1 个样本；
`r1_zero` 与 `r1_zero_three_shot` 以 `</answer>` 为 stop 串（保留在输出中），`question_only` 不设 stop。
`question_only` 用 `question_only_reward_fn`（解析最后一个 `\boxed{}`），两个 r1_zero 系列用 `r1_zero_reward_fn`。
原始输出：`outputs/prompting_baselines-20261204-153134-200230/`。

## (a) 评测指标与解析失败分析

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

## (b) 各 prompt 下的模型行为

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

## 说明与局限

- **单样本单 seed**：每题只采样 1 次（temperature 1.0），结果有采样噪声。
- **question_only 的同 seed 伪影**：171 条回答起始不同，后面却收敛到逐字相同的一段文字
  （`"\n\nDo not just list concepts, but develop each one in detail ..."`，结尾也相同）。
  怀疑与 vLLM 对整批请求使用同一个 `seed` 有关；另外两个 prompt 没有出现这种现象。
  这些都属于 ③ 类，不影响准确率结论，但会夸大 question_only 的截断比例。
  若要稳妥，可以给每题不同 seed（或 `seed=None`）重跑 question_only 做核对。
- **人工核对是抽样**："对了但没解析出来"的数量是启发式筛选加人工抽查后的估计，不是全量逐条标注。
