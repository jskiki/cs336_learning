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
- **分析**：`Note/homework5.md`（原 `writeup/prompting_baselines.md`，已改名并移到 Note），(a)(b) 已写完，中文。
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

### review 记录

已处理（2026-12-08，未提交）：
- 新增 `pack_prompt_and_output_ids`（直接接收 id 列表）和 `grpo_train_step_from_tensors`（接收张量）；`grpo_train_step` 只负责分词再转调。训练脚本走 token_ids，测试适配器仍走字符串。
- 每个 microbatch 只截到自己最长回答的位置。已和朴素实现对比：GA=1/2/3/5/16 时 loss、grad_norm 一致，参数差 ≤1.2e-7。
- `reward_mean` 去重；metadata 里已 `.item()`。
- `vllm_utils.VLLMCompletion` 新增 `prompt_token_ids`，取自 vLLM 0.19.1 的同名字段（开 `return_token_ids` 时，每个 choice 都带；index 按 prompt 优先、组内连续）。

仍待处理 / 注意：
1. 建议在 metadata 里返回逐条 `raw_rewards`，供 rollout 表和 pass@k 使用。
2. 可选：跳过优势全为 0 的 microbatch，省下起步阶段的计算。注意它对 AdamW 动量的影响和熵统计口径。
3. `if width == 0: continue` 是死代码。
4. 接入 token_ids 前抽样核对：`decode(token_ids)` 是否以 `text` 开头，`</answer>` 边界的偏差比例；组内顺序。
5. 训练采样的 seed 按 run_seed 和 step 派生，不要每步都固定 0。
6. 第 5 节扩展时注意：
   - "std 为 0 时优势置 0"这条规则，只适用于除以 std 的情况。`baseline="none"` 时不应该置 0；`normalizer="mean"` 时要处理的是均值为 0。
   - 用 constant 归一化时，梯度累积的缩放方式也要改。
   - 第 6 节的 `old_log_probs` 要按同样的 `width` 截断。

## 第 4.3 节训练脚本（进行中）

- 文件：`scripts/grpo.py`（训练）、`scripts/modal_grpo.py`（统一 Modal 入口，`@app.cls` + `with_options`，`--gpu` 默认 L40S:2，`--run-name` 必填，`--seeds` 并行）。
- 支持续跑（`--resume`）、整批熵统计、跳过全零优势的 microbatch，跑完保存 `final_model/`。
- 显存：双 L40S；`--grad-accum 64`（每个 microbatch 4 条）。three-shot 在 microbatch 8 条时，PyTorch 保留显存峰值 43.3/44.4 GiB，太紧。
- **check50（2026-12-11，seed 0，r1_zero，50 步）**：
  - val 准确率：0.1% → 1.9% → 3.4% → 5.2% → 5.2% → 3.2%（第 0/10/20/30/40/50 步）；
  - 约 6.9 秒/步，200 步约 25 分钟；第 20 步断点的远程续跑已验证。
  - 现象：回答长度从约 95 token 缩到约 15 token，几乎没有推理过程，只写一个算式就给答案，格式正确率 99%。第 40 步之后，错误回答变长，开始出现 `</think> <think>` 循环、不闭合 `</answer>`、编造下一轮 `User:` 等情况，第 50 步格式正确率掉到 56%。和 Dr. GRPO 指出的序列归一化长度偏差相符，暂未发现代码问题。

- **std200-s0（2026-12-11，seed 0，r1_zero，200 步，双 L40S，grad-accum 64）**：
  - val 准确率：0.1% → 27.7%（第 50 步）→ 40.4%（第 100 步）→ 峰值 47.6%（第 180 步）→ 46.7%（第 200 步）；最终格式正确率 97.6%。
  - 约 11.9 秒/步（训练 5.6、生成 3.3、同步 0.7，评测每次约 13 秒，checkpoint 每次约 37 秒），总计约 40 分钟，另加启动时间。
  - 训练过程分三段：
    - 第 0–30 步：回答很短（约 35 token），准确率约 5%；
    - 第 30–50 步：回答变长到约 125 token，格式正确率短暂下滑，准确率跳到 28%；
    - 第 50 步之后：准确率缓慢上升到约 45%，熵从 1.08 降到 0.13，pass@8 约 0.8。
  - **修正 check50 的判断**：check50 第 40–50 步的"格式崩坏、回答变长"，其实就是这次第二段转折的开始，不是训练失稳。
  - 最终模型保存在 volume 的 `grpo/std200-s0/final_model/`。

- **Colab 单卡 A100（2026-12-11 起，Modal 额度不够）**：剩下的 seed 1–3 改在 Colab 上跑。下面四个文件都是 Claude 写的基础设施，现有代码没有改动：
  - `cs336_alignment/vllm_colocated.py`：`ColocatedVLLM`，接口和 VLLMServer 相同。vLLM 在训练进程内运行（需要 `VLLM_ENABLE_V1_MULTIPROCESSING=0`），用 `apply_model` 和 `load_weights` 同步权重；开启 sleep mode，训练时 vLLM 把权重卸到 CPU，并释放 KV cache。
  - `scripts/grpo_colab.py`：把 VLLMServer 换成 ColocatedVLLM 后调用 `scripts/grpo.py` 的 `train()`；没装 flash-attn 时改用 sdpa；vLLM 显存比例默认 0.3。
  - `scripts/colab_probe.py`：探针，检查生成、sleep/wake、权重同步是否生效。
  - `notebooks/grpo_colab.ipynb`：在 Colab 上运行的笔记本，依次是挂载 Drive、安装依赖、探针、3 步冒烟测试、正式运行和续跑。
  - 状态：只在本地验证过能编译、参数解析正确，**还没在 GPU 上跑过**。最后没用 Colab，在 A800 上用的就是这套代码。

- **A800 单卡（2026-12-14，AutoDL，ssh 别名 `a800new`，项目目录 `/root/autodl-tmp/a5`，环境变量见 `/root/autodl-tmp/env.sh`）**：
  - 环境：
    - torch 从 PyTorch cu129 源按链接下载，其余依赖走阿里云镜像；
    - 模型的大文件从 ModelScope 下载，sha256 已核对，与 HF 一致（hf-mirror 有流量限制）；
    - W&B 接口在这台机器上返回 403，所以用 `WANDB_MODE=offline` 离线记录。
  - 运行：探针和冒烟测试都通过。seed 1 每批 4 条（`--grad-accum 64`）；seed 3 和 seed 2 每批 16 条（`--grad-accum 16`）。16 条因为 padding 更多，训练反而慢约 35%，数学上和 4 条等价。每个 seed 约 33–46 分钟。
  - 两个 seed 同时跑在一张卡上不可行：vLLM 按整卡已用显存计算 KV 预算，两个进程会互相挤。

- **std200 四个 seed 汇总（验证集 1024 题）**：

  | seed | 最终准确率 | 峰值 | 首次 ≥25% 的步数 | 最终平均长度 |
  |---|---|---|---|---|
  | 0（Modal 双 L40S） | 46.68% | 47.56%（第 180 步） | 50 | 126 |
  | 1 | 47.75% | 47.75%（第 200 步） | 70 | 150 |
  | 2 | 52.05% | 52.25%（第 190 步） | 30 | 187 |
  | 3 | 45.31% | 45.31%（第 200 步） | 90 | 146 |

  - 平均最终准确率 **47.95%**，标准差 2.91，满足 ≥25% 的要求。
  - seed 1 起步很慢：前 30 步只更新了 1 次，因为初始准确率约 0.1%，大部分组 8 个回答全错。
  - seed 2 没有经过"短回答"阶段，直接在长回答上学会，第 30 步就达到 27%。
  - 结果在本地 `outputs/grpo_a800/`（不含 final_model）。seed 2（最好的一个）的 final_model 已下载到本地 `outputs/models/grpo-std200-seed2/`（2.8 GB，sha256 与服务器一致），服务器上也保留一份；seed 1、3 的 final_model 已删除。W&B 离线记录对应关系：`offline-run-20261214_131501`=seed1，`_134750`=seed3，`_142359`=seed2，另外两个是冒烟测试。W&B 已从本地同步上传。seed 0 数据另存在 `outputs/grpo_modal_seed0/`，50 步试跑在 `outputs/grpo_modal_check50/`。

- **学习率扫描（2026-12-14，A800 单卡，`/root/autodl-tmp/run_lr.sh`，每次 22–35 分钟）**：

  | 学习率 | seed 0 | seed 1 | 平均 |
  |---|---|---|---|
  | 3e-6 | 9.96% | 5.66% | 7.8% |
  | 1e-5（std200 的 4 个 seed） | 46.68% | 47.75% | 47.9%（另两个 seed 52.05%、45.31%） |
  | 3e-5 | **5.47%（发散）** | 47.17% | 26.3% |

  - 3e-6：前 100 步几乎不动，到第 200 步仍在上升。不是发散，是 200 步不够。
  - 3e-5 seed 0：第 13 步后崩坏，开始编造对话；第 14–36 步整批优势为 0，没有任何更新；之后恢复格式，但卡在约 34 token 的短答案（熵 0.08，85% 的组组内标准差为 0）。3e-5 seed 1 正常，结论是高学习率的方差大。
  - 结论：继续用 1e-5。
  - 本地数据在 `outputs/lr_sweep/`；作图脚本 `scripts/plot_lr_sweep.py`，图 `Note/figures/grpo_lr_sweep.png`。
  - W&B 离线记录在 `outputs/lr_sweep/wandb/`（`_152840`=3e-5 s0，`_155059`=3e-6 s0，`_161629`=3e-5 s1，`_165159`=3e-6 s1），**还没同步**：`uvx wandb sync outputs/lr_sweep/wandb/offline-run-*`。

- **提示消融（2026-12-14 晚，A800 单卡，`/root/autodl-tmp/run_ablation.sh`）**：

  | 提示 | seed 0 | seed 1 | 平均 |
  |---|---|---|---|
  | r1_zero（std200） | 46.68% | 47.75% | 47.9%（4 个 seed） |
  | question_only | 43.16% | 30.86% | 37.0% |
  | r1_zero_three_shot | 52.15% | 51.17% | 51.7% |

  - three-shot 第 0 步就有 20.5%，没有冷启动；两个 seed 几乎一样。
  - question_only seed 1 养成了"先写 \boxed 答案、再推理"的习惯（1022/1024 条），回答长、准确率低。
  - **three-shot seed 0（52.15%）是目前最好的模型**，最终模型保留在服务器 `outputs/prompt_ablation/r1_zero_three_shot-seed0/final_model`（没有下载到本地）。其余运行的最终模型已删除。
  - 本地数据 `outputs/prompt_ablation/`；图 `Note/figures/grpo_prompt_ablation.png`；W&B 离线记录在 `outputs/prompt_ablation/wandb/`，**未同步**。
  - 服务器磁盘：每次运行需要约 18 GB 空闲（checkpoint 约 9 GB，保存时短暂存在两份），最终模型 2.8 GB。运行脚本会在准确率没有超过当前最好成绩时自动删除最终模型（删除路径必须写成绝对路径）。

## 书面报告（`Note/homework5.md`，2026-12-14）

- 原 `writeup/` 目录已删除，里面的 `homework5.md` 和 `note.md`（空文件）移到了 `Note/`。图片在 `Note/figures/`，作图脚本是 `scripts/plot_std200.py`。
- 报告由用户要求、Claude 撰写，已完成以下部分：
  - §3 `prompting_baselines`；
  - §4 `baseline_calcs`、`grpo_experiments_standard_on_policy`（a、b、c 三问，含 4 个 seed 的图和训练前后回答示例）；
  - §5 书面题：`think_about_length_normalization`、`think_about_rft`、`derive_difficulty_reweightings`、`think_about_advantage_normalization`；
  - §6 书面题：`derive_surrogate_objectives`、`think_about_importance_reweighting`。
- 2026-12-14 补充：`grpo_learning_rate`（报告 §4 末尾的新小节，含图和分析）。
- 2026-12-14 晚补充：`grpo_prompt_ablation`。第 5 节代码已完成（用户编写，Claude 用朴素参考实现核对了梯度和熵），提交 `de9dbe2`。
- 待完成：第 5 节实验（16 次运行）；第 6 节的实现题和实验；try_your_own。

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
