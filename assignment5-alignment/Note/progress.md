# 作业五进度说明（截至 2026-12-08）

给新会话接手用。讲义以英文 PDF `cs336_spring2026_assignment5_alignment.pdf` 为准；
`cs336_spring2026_assignment5_alignment_zh-CN.md` 是中文译本，未逐句核对。

## 分工约定

- **代码由我（用户）自己写，Claude 只做 review**：对照讲义、跑测试和小例子、指出问题，不直接改作业代码。
- 环境、Modal 这类基础设施问题，Claude 可以直接修。
- 回复用中文。

## 环境（已完成）

- **本地**：`uv sync` 后，Mac 上可以跑单元测试（用 `tests/fixtures/tiny-gpt2`）。
- **Modal**：`cs336_alignment/modal_utils.py`
  - `SUNET_ID="jskiki"`，默认 `GPU="B200:2"`，`RUN_TIMEOUT_SECONDS` 为 1 小时；
  - 已去掉对 CLAUDE.md / AGENTS.md 的打包。
  - **镜像构建版本固定为 `2025.06`**：锁定的 modal 1.4.2 不支持账户默认的 2026.10；升级 modal 会和 vllm 0.19.1 的依赖冲突。
  - **Volume**：
    - `cs336-a5-hf-cache-jskiki`，挂在 `/root/.cache/huggingface`，OLMo-2-0425-1B 权重已缓存；
    - `cs336-a5-outputs-jskiki`，挂在 `/root/outputs`。
  - Modal secret `wandb` 已创建。
  - **运行方式**：在作业目录下执行，并且要关掉本地代理（必要时离开 sandbox）：
    `env -u HTTPS_PROXY -u HTTP_PROXY -u https_proxy -u http_proxy -u ALL_PROXY -u all_proxy uv run modal run <script>`
  - 远端命令用 `"python"`，不要用 `sys.executable`。后者是本机路径。
  - 容器里没有时区数据库，不要用 `ZoneInfo`，改用固定偏移，例如 `timezone(timedelta(hours=8))`。
- **`scripts/modal_smoke.py`**：B200×2 冒烟测试，已通过。覆盖 flash-attn 加载 OLMo、vLLM 生成、NCCL 权重同步。
- **省钱思路**：调试训练脚本时可以临时换便宜的卡，比如 `A10:2` / `L40S:2`，同时调大超时。T4 不支持 bf16 和 flash-attn2，不能用。正式实验前，先比较 B200 和 H100 跑同样步数各花多少钱，再决定用哪个。

## 第 3 节 prompting 基线（已完成，已提交）

- **脚本**：`scripts/eval_prompting.py`。
- **结果**：`outputs/prompting_baselines-20261204-153134-200230/`，在 .gitignore 里，Modal volume 里也有一份。
  - 准确率：question_only 0.23%，r1_zero 0.08%，r1_zero_three_shot 18.57%。
- **分析**：`writeup/prompting_baselines.md`，(a)(b) 已写完，中文。
- **已知现象**：
  - question_only 有 171 条回答收敛成一模一样的文本，怀疑是因为所有 prompt 共用 `seed=0`；
  - r1_zero 的 `<answer>` 里几乎总是一整句话，所以零样本准确率接近 0。

## 第 4.2 节 GRPO 组件（已完成，`cs336_alignment/grpo.py`，adapters 只做转调）

`tests/test_grpo.py` 通过 7/19。剩下的 12 个属于第 5、6 节，失败是正常的。

| 组件 | 要点 |
|---|---|
| `tokenize_prompt_and_output` | 先分别分词再拼接，右侧补 pad；`response_mask` 是 bool，和 labels 对齐 |
| `get_response_log_probs` | 每 256 个位置分一块，用 logsumexp + gather，再加 checkpoint 省显存；熵在 no_grad 下算 |
| `compute_rollout_rewards` | 返回 float32 奖励，以及三项奖励各自的均值 |
| `compute_group_normalized_rewards` | 只支持 mean+std；std 为 0 的组优势置 0；记录 `zero_std_group_fraction` |
| `compute_policy_gradient_loss` | 只支持 `"none"`；返回 `-A * log_prob`，形状 (B, T) |
| `aggregate_loss_across_microbatch` | 只支持 `"sequence"`；外层分母是序列总数 B，空回答也计入 |
| `grpo_train_step` | 整批打分、算优势、tokenize 后切 microbatch；每份乘 `n_mb / B` 再 backward；梯度裁剪、step、`zero_grad(set_to_none=True)`。已验证 GA=1/2/3/8 结果一致 |

### review 遗留的建议（尚未处理）

1. **用 vLLM 的 token_ids 训练**：
   - 把 rollout 文本重新分词，和 vLLM 实际采样的 token 对不上：r1_zero 有 42%，三样本有 13%。
   - 建议把 `grpo_train_step` 里"分词之后"的部分拆成一个接收张量的内部函数。训练脚本直接用 vLLM 的 `token_ids` 拼出 input_ids、labels、mask；测试的适配器仍然走字符串分词。
   - 接入前先抽样核对：`token_ids` 解码后是否等于 `text`，`</answer>` 的边界是否对齐。
2. **每个 microbatch 只补到自己的最长长度**：现在是整批统一补齐到最长序列，按基线的长度分布估计，计算量约为 1.75 倍。第 6 节的 `old_log_probs` 要按同样的列一起截断。
3. **metadata 里 `reward_mean` 重复**：来自两个函数，值相同，删掉一个即可。
4. **记录日志时**：张量型的 metadata 要先 `.item()` 再交给 wandb。
5. 第 5 节扩展时注意：
   - "std 为 0 时优势置 0"这条规则，只适用于除以 std 的情况。`baseline="none"` 时不应该置 0；`normalizer="mean"` 时要处理的是均值为 0。
   - 用 constant 归一化时，梯度累积的缩放方式也要改。

## 下一步

1. **4.3 节训练脚本 `scripts/grpo.py`**（作业题 `grpo_experiments_standard_on_policy`）：
   - 讲义给的超参数：
     - n_train=6400，n_val=1024，200 个 rollout 步，lr=1e-5；
     - rollout 批大小 = 训练批大小 = 256（32 道题 × 8 个回答），梯度累积 32 步；
     - 采样 temperature 1.0、max_tokens 512、stop `</answer>`；
     - max_grad_norm 1.0，AdamW(betas=(0.9, 0.95), weight_decay=0)。
   - 使用零样本 r1_zero prompt；训练集用 `data/gsm8k/train.jsonl`，验证集用 test.jsonl。
   - 每 10 步在 1024 条验证题上评测；每 40 步把训练 rollout 记录到 wandb。
   - 先跑约 50 步，确认验证奖励在上升；之后用 4 个 seed 正式跑。要求 4 个 seed 的平均验证准确率 ≥ 25%。
   - 需要记录到 wandb 的指标：loss、梯度范数、token 熵、训练奖励（总奖励和格式奖励）、验证准确率。
   - 训练起点的准确率接近 0，前几步大部分组全错、没有梯度，这是正常的。
2. **4.1 节推导题 `baseline_calcs`**（尚未做）。
3. 之后进入第 5 节（Dr. GRPO、RFT、MaxRL）和第 6 节（off-policy、GSPO）。
