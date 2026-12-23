# 作业五进度说明（截至 2026-12-23，最新状态见文末）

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

## 当前状态与交接（2026-12-15 16:30，新会话从这里接着做）

### 2026-12-17 下午：Colab 会话丢失，已重新排队
- 约 13:40 A100 会话被回收。
  - 推测原因：本机拉取脚本随 Claude 进程一起停了，之后 Colab 内核没有任何活动，被当作空闲回收。
  - 丢失的：gspo-seed0（没拉回来），以及 noclip-seed0 的最终模型（53.81%）。
  - 已保存到本地：naive / noclip / clip 三个 seed0 的结果。
- seed0 的结果：
  - naive 46.78%
  - noclip **53.81%**（目前最好）
  - clip 49.51%：clip_fraction_active 只有 0.7–1.0%，第 1 份为 0
- 新方案：本机守护进程 `scratchpad/colab_daemon.sh`（nohup，PPID=1，不依赖 Claude 进程）
  - 自动申请 A100 → 装环境 → 启动 `colab_offpolicy2.sh`（从 gspo-seed0 开始，共 13 次，阈值 53.81%）；
  - 之后每 2 分钟检查一次，这同时起到内核保活的作用；
  - 每跑完一次就拉取结果；超过 53.81% 的模型下载到 `outputs/models/<run>/`；
  - 日志：`scratchpad/colab_daemon.log`，其中 EVENT 行是关键事件。

### 2026-12-17 第 6 节正式实验在 Colab A100 上运行
- 会话 `a5`：A100-SXM4-40GB，09:48（新加坡时间）申请到。每小时约 9.5 单元，开跑时余额约 186 单元。
- 环境：/content/a5，uv sync --extra gpu，约 4 分钟；flash-attn 可用。
- 冒烟测试通过：第 1 份 minibatch 的 log s 为 0、裁剪比例为 0，耗时和 A800 基本一样。
- 队列：`/content/colab_offpolicy.sh`。4 个 seed 交替，每个 seed 依次跑 naive → noclip → clip(0.2) → gspo(3e-4)。
  - 公共参数：--train-batch-size 8 --grad-accum 1，其余都是标准 GRPO 的默认值（sequence 归一化、std）。
  - 最终准确率不超过 52.15% 就删除 final_model。
  - 10:08 开始，日志在 `/content/outputs/offpolicy_runner.log`。
  - 本机脚本 `colab_pull_next.sh` 每跑完一次就把结果拉到 `outputs/offpolicy/`（不含模型和 checkpoint），W&B 离线记录也一起拉。
- 注意：
  - `colab ssh` 断开后会话会残留（HTTP 429），要改用 `colab exec`，通过 Python subprocess 执行命令（scratchpad 里的 colab_peek.sh）；
  - Colab 磁盘是临时的，会话停掉后数据就没了。

### 2026-12-16 尝试 Colab CLI（google-colab-cli 0.8.1，已登录）
- 账户能开的 GPU：A100、G4、L4、T4，不能开 H100。查询方式：`colab --logtostderr usage` 返回的 eligibleGpus。
- 17:00–17:45 用 CLI 申请 A100（High-RAM 和普通规格都试过）、G4、L4，全部返回 HTTP 503，没开到。
- 应用户要求，已停掉所有 Colab 会话；当时余额 187.21 单元，消耗 0/hr。
- 网页上"断开连接"不会删除运行时，运行时会继续计费（A100 High-RAM 约 13.18 单元/小时）。
- 已准备好：
  - 代码包 `a5_code.tgz`，54 MB；
  - 安装脚本 `colab_setup.sh`（uv sync --extra gpu + 下载 OLMo）。
  - 两个都在 scratchpad 里，scratchpad 可能会被清空；重新生成的方法：把同步服务器时用的 rsync 排除规则改成 tar 的排除参数，再打一次包。
- 第 7 节 try_your_own 的候选方案（用户还没选）：
  1. 负优势乘 λ（比如 0.5），在 GRPO_constant 基础上改，我推荐这个；
  2. 用 pass@k 权重 k(1−p̂)^(k−1) 作为 advantage normalizer；
  3. 非对称裁剪（clip-higher），在 offpolicy_clip 基础上改。
  - 注意：整批乘同一个常数的改动（RLOO、整批 std 归一化）会被 AdamW 抵消，几乎没有效果。

### 2026-12-16 换机器：A800 实例停用，数据已全部拉回本地
- 实验数据：`outputs/grpo_a800`、`lr_sweep`、`prompt_ablation`、`variants`（含 `dr_grpo-seed3-rerun`）。已用 rsync 核对，与服务器一致。
- 模型：
  - `outputs/models/grpo-three-shot-seed0/`（52.15%，目前最好）；
  - `outputs/models/grpo-std200-seed2/`（52.05%）。
  - 两者的 sha256 都和服务器一致。
- `outputs/a800_misc/`：
  - 9 个原先本地没有的 W&B 离线记录（12-14 的冒烟测试，12-16 的 gspo 冒烟测试）；
  - `smoke5/6/6b` 的输出；
  - 队列日志、环境安装日志；
  - `server_scripts/`：所有 run_*.sh、env.sh、诊断脚本。
- 没有拉回：hf-cache（OLMo 原始权重，可以重新下载）和 .venv。新机器需要重新配置环境，参考 `server_scripts/env.sh`、`dl*.sh`，以及上面写的安装方式。
- 第 6 节正式实验（16 次运行，每次约 45 分钟）还没开始，要在新机器上跑。

### A800 服务器（克隆后的新实例，已停用）
- ssh 别名仍是 `a800new`，已改指向新实例：`connect.nma1.seetacloud.com`，端口 **29476**（原实例 38350 已废弃，`~/.ssh/config` 里有注释）。密钥免密登录可用。
- 服务器没有系统 python3，要用 `/root/autodl-tmp/a5/.venv/bin/python`；生成脚本请在本地写好再 `scp` 上去。
- 同步代码（只传代码，不传数据）：
  `rsync -az --exclude .venv --exclude outputs --exclude wandb --exclude data --exclude '*.egg-info' --exclude __pycache__ --exclude .pytest_cache --exclude Note --exclude experiments --exclude '*.pdf' --exclude .DS_Store ./ a800new:/root/autodl-tmp/a5/`，之后用 md5 核对 `cs336_alignment/grpo.py`、`scripts/grpo.py`。
- **W&B 在服务器上返回 403**，一律 `WANDB_MODE=offline`（env.sh 已设），离线记录拉回本地后用户自己 `uvx wandb sync`。
- 启动长任务：`(setsid nohup bash xxx.sh > log 2>&1 < /dev/null &)`；进程忽略 SIGHUP，关掉 Claude 不影响。
- **删除命令必须写成绝对路径**（含变量的 `rm -rf $O/...` 会被安全检查拦下）。
- 磁盘：50 GB，现在约 27 GB 空闲。每次运行需约 18 GB 空闲（checkpoint 约 9 GB，保存时短暂两份），最终模型 2.8 GB。运行脚本在最终准确率 ≤ 当前最好成绩时自动删除最终模型（用户已同意此规则）。
- **目前最好的模型**：three-shot seed 0（52.15%），只在服务器 `outputs/prompt_ablation/r1_zero_three_shot-seed0/final_model`；std200 seed 2（52.05%）在本地 `outputs/models/grpo-std200-seed2/`。

### 第 5 节实验（已完成，2026-12-15 11:57–21:15，已写进报告）
- 4 个变体 × 4 个 seed，全部完成，没有报错。最终模型都没有超过 52.15%，已经全部自动删除。
- 最终准确率：

  | 变体 | 各 seed 结果 | 均值 | 标准差 |
  |---|---|---|---|
  | GRPO_constant | 48.44 / 48.34 / 50.98 / 48.73 | 49.12% | 1.25 |
  | Dr_GRPO | 47.85 / 47.27 / 49.61 / 6.35 | 37.77%（中位数 47.56%） | 20.97 |
  | RFT | 47.95 / 46.97 / 44.04 / 41.99 | 45.24% | 2.73 |
  | MaxRL | 45.80 / 48.14 / 49.02 / 47.17 | 47.53% | 1.38 |

- dr_grpo-seed3 不是发散，而是长推理样本被彻底淘汰，陷入吸收态：第 50 步起验证集长回答（>40 token）占比一直为 0，短答案只有 4%–6% 准确率。
  - 19 次运行中有 8 次经历过短答案阶段，其余 7 次都走了出来，起步前长回答剩得越少，走出来越晚。
  - 假说：不同变体给难题组和易题组的相对权重不同，Dr_GRPO 对难题组（多为长推理答对）的偏向最弱。证据很弱，只有 1 次失败。
  - **重跑（2026-12-16 10:42–11:10，同配置，`dr_grpo-seed3-rerun`）**：最终 44.82%，第 110 步越过 25%，说明原运行的失败主要是偶然。训练不是确定性的：第 1 步梯度逐位相同，但第 10 步验证回答只有 622/1024 条相同。数据在 `outputs/variants/dr_grpo-seed3-rerun/`，W&B 离线记录是 `offline-run-20261216_104237`。
  - 详细分析在报告 §5「`Dr_GRPO` 在 seed 3 上为什么失败」，配图 `Note/figures/grpo_variants_seed3.png`。
- 报告：`Note/homework5.md` §5 `grpo_experiments_variants_on_policy`。图：`Note/figures/grpo_variants_{final,curves}.png`，作图脚本 `scripts/plot_variants.py`。
- 数据：本地 `outputs/variants/`（不含模型和 checkpoint，包括队列日志）。W&B 离线记录在 `outputs/variants/wandb/`（17 个，其中第一个 `115548` 是空记录），**没有同步**。
- 服务器上 `/root/autodl-tmp/outputs/variants/` 仍保留一份（313 MB，不含模型）。

### 第 6 节代码（用户在写，Claude review）
- 已完成第 1 步（未提交）：`compute_policy_gradient_loss` 支持 `noclip` 和 `grpo`。review 结论：正确。已核对 7 个手算例子（含 A<0 分支、A=0）、noclip 梯度 = −A·w、w=1 时与 `none` 梯度相同、传 mask 时 padding 极端值不产生 NaN。`metadata["clipped"]` 是 (B,T) 布尔张量。gspo 分支目前抛 NotImplementedError。
- 不传 mask 时 padding 极端值会让 loss 溢出成 inf：训练步骤里**必须传 `batch_mask`**。
- 第 2 步 gspo 已完成（2026-12-15，未提交），review 结论：正确。
  - 核对内容：手算例子（含 A<0、裁剪两侧）、不裁剪时梯度与式 65 一致（误差 4e-9）、sequence 汇总后等于式 62、零长度回答 s=1 且梯度为 0、裁剪区梯度为 0、padding 极端值不产生 NaN、2000 token 长序列数值稳定、长度为 1 时与 grpo 一致。
  - 注意：gspo 的 `metadata["clipped"]` 形状是 (B,)，grpo 的是 (B,T)。第 3 步统计 clip_fraction 前要统一。
  - 零长度回答的 loss 在 padding 位置是 −A，非零，只是被 mask 掉了，所以汇总时必须带 mask。
- 第 3、4 步已完成（2026-12-15，未提交），review 结论：正确，19/19 测试通过。
  - 核对内容：用小 GPT-2 在 CPU 上，把 `run_rollout_updates` 和朴素参考实现（同一个排列，不筛选、不截宽度，每份算 loss → backward → 裁剪 → step）逐项对比。
    - 覆盖 none/noclip/grpo/gspo × (tbs,ga) = (32,4)/(8,1)/(8,3)/(4,2)：参数差 ≤1.2e-7，clip_fraction 完全一致。
    - 只有一份时，grpo 与 none 的参数完全相同。
    - old_log_probs 分块算与整批算相差 2.4e-7。
    - 第 1 份 minibatch 在 gspo eps=1e-6 下 clip_fraction=0。
  - 注意：
    - 已加 `clip_fraction_active`（分母只算 active token，报告用它；旧的 `clip_fraction` 保留）。
    - 已加 `clip_fraction_first`、`max_abs_log_ratio_first`（每批回答第一份实际更新的 minibatch）。
      - CPU 上两者都是 0。GPU（bf16）上还要在冒烟测试里看。
      - 口径：grpo 是 token 级 |log w| 的最大值，gspo 是序列级 |log s| 的最大值。和 log(1+ε)≈ε 比较。
    - `--grad-accum` 必须显式设为 ≤ train_batch_size（讲义用 1）。
    - 熵是 32 次更新过程中的平均值。
- **GSPO 数值噪声问题（2026-12-16）**：
  - 冒烟测试发现：在 θ0 处 |log s| 有 1e-3 到 2e-3，是 ε=3e-4 的 3 到 7 倍，整批裁剪比例约 50%，都是假裁剪。
  - A800 上的诊断结论：
    - 误差完全来自批次组成和张量宽度不同；
    - 开不开梯度、train/eval 模式都不影响，结果逐位相同；
    - bf16 相对 fp32 的序列平均误差中位数是 1.2e-3。
  - 用户已修复：新增 `_active_microbatch_plan`，训练和 `compute_old_log_probs`（新签名需要 train_batch_size、gradient_accumulation_steps、advantages）共用这个函数。现在是先打乱，再按训练时完全相同的切分方式算 old。
  - review 结论：正确。
    - CPU 上 old 与训练前向的最大差为 0.0；
    - 不活跃的行保持为 0；
    - 朴素实现的对比全部通过；
    - gspo ε=1e-12 时，第 1 份 clip_fraction 也是 0；
    - 19/19 测试通过。
  - **GPU 冒烟测试复验（15:43，`outputs/smoke6b`，A800）**：
    - 所有步的 `max_abs_log_ratio_first` 都是 0.0，`clip_fraction_first` 都是 0，修复生效。
    - 整批 `clip_fraction_active` 仍有 41%–53%，单份最高 100%。这是第 2 份之后参数变化（加上 bf16 舍入）造成的；GSPO 论文也报告过 GSPO 的裁剪比例远高于 GRPO。
    - 耗时：r1_zero 训练部分 3.4–3.9 秒/步（同策略约 2.9 秒）；three-shot 11.5–14 秒/步（同策略 8.6–9.6 秒）。
    - 估计第 6 节每次运行约 45 分钟，16 次约 12 小时。
    - 每份 8 条的梯度范数均值 1.5–2.0，大部分更新会触发 1.0 的梯度裁剪。
- 剩余步骤：
  3. 训练步骤：传 `old_log_probs`、`cliprange`；old_log_probs 要和其他张量同样做 active_mask 筛选、tensor_split、宽度截取；传 `batch_mask`；汇总 `clip_fraction`（按回答 token 平均）。测试 `-k test_grpo_train_step_off_policy`。
  4. `scripts/grpo.py`：更新前用 HF 模型 no_grad 算 old log-prob（不要用 vLLM 的 logprobs）；`--train-batch-size`（默认 = rollout 批大小）、`--importance-reweighting-method`、`--cliprange`；每批回答更新 256/8 = 32 次；32 次的 loss/grad_norm/clip_fraction 取平均（可加最大值）；续跑 config 用 setdefault 兼容旧运行。检查：第 1 份 minibatch 的 w 应全为 1、裁剪比例为 0。
- **已决定（2026-12-15）：做法 B**。先在全部 256 条上打分、算优势、算 old log-prob，再随机打乱，切成 32 份 × 8 条，每份做一次 optimizer step。训练步骤要加一个可选参数，用来传入算好的优势（不传时仍在内部算，测试接口不变）。（做法 A 是按顺序切，每份正好是一道题的 8 个回答，已放弃。）
- review 要额外查：A<0 分支、NaN、朴素参考实现（不切分不筛选）对比梯度、GSPO 零长度回答、GPU 冒烟测试中首个 minibatch w=1。
- 第 6 节实验：offpolicy_naive / noclip / clip（cliprange 0.2）/ gspo（cliprange 3e-4）各 4 个 seed，要记录裁剪比例。

### 其他待办
- `try_your_own`：等第 5、6 节结果出来再设计（只改已有方法的一个因素）。
- 打包提交：报告转 PDF，`test_and_make_submission.sh` 生成 code.zip。
- 学习率扫描、提示消融、第 5 节变体的 W&B 离线记录还没上传（`outputs/lr_sweep/wandb/`、`outputs/prompt_ablation/wandb/`、`outputs/variants/wandb/`），由用户自己 `uvx wandb sync`。
- git：最近提交 `af74c78`（提示消融写进报告）。第 6 节第 1 步的改动和本文件的这次更新都还没提交。

### 2026-12-19 Colab 第 6 节续跑（网页开卡 + CLI 接管）
- CLI 申请 A100 一直 503（google-colab-cli#292/#273 的已知问题，网页端正常）。改为网页开 A100（us-east1，40GB），用 `outputs/colab_scripts/colab_adopt.py` 登记为 CLI 会话 a5。
- 脚本都在 `outputs/colab_scripts/`（scratchpad 会被清空）：守护进程 `colab_daemon.sh`（日志 `colab_daemon.log`），代码从 GitHub 拉、GSM8K 从 openai/grade-school-math 拉（md5 已核对）。
- gspo-seed0：47.95%，裁剪比例约 47%（clip 约 0.9%）。
- 为第 7 节留预算：**seed 3 的 4 次不跑**。做法是在远端给 4 个 seed3 目录各放一个 `{"skipped": ...}` 的 completed.json，队列会跳过它们。以后要补跑，先删掉这 4 个文件。

### 2026-12-19 第 7 节代码和排队
- 用户让 Claude 写第 7 节代码（一次性例外）：
  - `compute_group_normalized_rewards` 新增 `advantage_normalizer="pass2"`：中心化奖励乘 (G-1-c)/(G-1)（要求 baseline=mean、二值奖励）。
  - `scripts/grpo.py` 新增 `--eval-n`（默认 1），n>1 时记录 `val/pass@1/2/4`（无偏估计），`val/reward` 是所有样本平均。
  - `tests/test_pass2.py`：权重、无偏性枚举（期望梯度 / pass@2 梯度 = 3/8，与正确率无关）、pass@k、多样本评测。23 个测试全过。
  - **还没 commit**（commit/push 被权限检查拦了），代码直接传到了 Colab 的 `/content/s7`。
- 排队：第 6 节结束后自动开始（远端 `/content/s7_chain.sh`）。`s_drgrpo-seed0..3`（Dr_GRPO：mean / none / constant）和 `s_pass_two-seed0..3`（pass2），按 seed 成对，`--eval-n 4`，输出 `/content/outputs/section7`，本机拉到 `outputs/section7/`。
- 本机 `s7_daemon.sh`：余额 < 8 单元时让队列不再开新运行；全部结束且都拉回后自动停掉 Colab 会话。

### 2026-12-19 21:47 第 7 节 seed 3 取消，改为补跑 naive seed 1
- 用户要求补跑第 6 节崩溃的 naive seed 1。余额只够一次，所以在远端创建 `/content/STOP_S7`：第 7 节跑完 seed 2 这一对后不再跑 seed 3（第 7 节最终是 3 对）。
- 远端 `/content/rerun_chain.sh` 等 `s7_runner.log` 出现 ALL_DONE 后运行 `/content/colab_rerun.sh`：`offpolicy_naive_rerun-seed1`，设置与原 naive-seed1 完全相同，输出 `/content/outputs/offpolicy`，日志 `/content/outputs/rerun_runner.log`。
- 本机 `s7_daemon.sh` 已停，换成 `outputs/colab_scripts/s7b_daemon.sh`（远端命令加了 300 秒超时，避免再卡住）：拉第 7 节剩下的结果到 `outputs/section7/`，补跑结果到 `outputs/offpolicy/`，补跑结束且都拉回后关闭会话。

### 2026-12-19 23:05 全部跑完，Colab 会话已关闭（余额 7.58）
- 第 7 节 3 对（seed 0–2）和 naive seed 1 补跑都已拉回本地（`outputs/section7/`、`outputs/offpolicy/offpolicy_naive_rerun-seed1/`）。
- 第 7 节 pass@1：Dr_GRPO 49.24/48.36/51.10，pass2 41.75/45.68/48.51；pass@4：67.68/70.70/70.80 对 64.06/69.73/70.61。pass2 没有超过基线，差距随 k 增大而缩小。
- naive 补跑最终 50.39%：第 28–30 步同样出现格式崩坏（格式正确率 7%→1%，长度约 320），但没有跌到 0，第 40 步前恢复。原来那次在第 27 步跌到 0 后再也没恢复。
- 待做：写第 6、7 节报告；同步 W&B 离线记录；用户要求时再 commit。

### 2026-12-19 第 6、7 节报告已写
- `Note/homework5.md`：§6 `grpo_experiments_off_policy`（3 个 seed，含 naive seed 1 补跑）和 §7 `try_your_own`（pass@2 留一优势对 `Dr_GRPO`，3 对）。原来的"待完成"一节已删掉。
- 图：`Note/figures/grpo_offpolicy_{final,curves,clip}.png`、`grpo_pass2.png`，脚本 `scripts/plot_offpolicy.py`。
- W&B：`outputs/offpolicy/wandb/` 里 `20261217_015703`、`_015926` 是冒烟测试，`_043539` 是会话丢失时没跑完的 gspo-seed0，同步时跳过；其余 13 个和 `outputs/section7/wandb/` 的 6 个都要同步（用户自己运行）。

### 2026-12-21 额外实验：示范答案帮 GRPO 走出冷启动（代码已完成，seed 1 正在跑）
- 两个实验：A = 用 GSM8K 自带解答做少量 SFT 热启动再 GRPO；B = 引导式 GRPO（全错的组注入一条示范答案）。实现要点在 `Note/coldstart_plan.md`。
- 用户决定：**代码由用户写，Claude review**；先只写代码，等充值或有 GPU 再跑（Colab 余额 7.58）。先各跑 seed 1。
- 代码（用户写、Claude review 过）：`cs336_alignment/sft_data.py`、`scripts/sft.py`、`scripts/grpo.py` 的 `--guide-all-wrong`；测试 `tests/test_sft.py`、`tests/test_guided.py`。引导式运行的 `reward_*`、`train/pass@k`、`zero_std_group_fraction` 等用注入前的奖励，注入后的另记 `guide/zero_std_group_fraction_after`。
- 在 AutoDL A800 上跑（`ssh a800new`，端口 2026-12-21 改为 13243）。脚本 `outputs/a800_misc/server_scripts/run_sftgrpo.sh`，日志 `/root/autodl-tmp/outputs/coldstart_runner.log`，结果在 `/root/autodl-tmp/outputs/coldstart/`。
- sft-seed1 已完成：68 步，55 秒，loss 0.96 → 约 0.65。guided-seed1 16:07 开始，之后接 sftgrpo-seed1。对照是 `outputs/grpo_a800/std200-seed1`（最终 47.8%，第 60 步才到 18%）。
- 早期结果：guided-seed1 第 10 步验证 7.2%（对照 0.1%）。
- 2026-12-21 结果（seed 1，验证 1024 题，temperature 1）：标准 GRPO 47.8%（第 60 步 18%）；引导式 GRPO **26.4%**（第 10 步 7.2%，第 20 步 14.5%，之后卡在 20–25%，熵一直 0.8–1.1）；SFT+GRPO **51.8%**（第 0 步只做 SFT 就有 14.8%，第 20 步 32.4%，熵正常降到约 0.15）。结果已拉回 `outputs/coldstart/`；两个 GRPO 的最终模型按规则在服务器上删了，`sft-seed1` 模型保留在服务器。
- 引导式失败的离线分析：模型并没有模仿示范写法（和示范的相似度与标准 GRPO 一样）；后期示范仍占正优势的 15–32%，每步约注入 12 组。主要怀疑：注入后同组 7 条错误回答被额外压低（标准 GRPO 里全错组没有梯度），导致熵降不下来。待做对照：同组其余 7 条优势置 0；示范优势上限 1；只在前 30 步注入。
- 2026-12-21 晚补充（全部跑完，结果已拉回 `outputs/coldstart/`，GRPO 最终模型都按规则删了；服务器上留着 `sft-seed0`、`sft-seed2`）：
  - SFT+GRPO：seed 0 / 1 / 2 = 50.68 / 51.76 / 50.39（平均 50.94）；标准 GRPO 46.68 / 47.75 / 52.05（平均 48.83）。配对差 +4.0 / +4.0 / −1.7。三个 seed 都在第 10 步超过 25%，波动更小。
  - 引导式只注入前 30 步（`--guide-until-step 30`，run `guided30-seed1`）：最终 47.36%，与标准 GRPO seed 1（47.75%）持平；第 50 步超过 25%（标准第 70 步）。第 30 步停止注入后熵从 1.16 降到第 80 步的 0.13，说明"一直注入"是引导式失败的主因。
  - `scripts/grpo.py` 新增 `--guide-until-step`（Claude 应用户要求直接实现）和 `guide/active` 指标，测试在 `tests/test_guided.py`。

### 2026-12-23 冷启动实验全部完成，报告 §8 已重写
- **新增运行**（A800，数据都在本地 `outputs/coldstart/`，GRPO 最终模型都按规则删了）：

  | 方法 | 运行名 | seed 0 / 1 / 2 | 均值 | 首次 ≥25% |
  |---|---|---|---|---|
  | 注入，只前 30 步 | `guided30-seed{0,1,2}` | 48.93 / 47.36 / 48.14 | 48.14 | 50 / 50 / 60 |
  | 辅助 SFT，全程 λ=0.31（实验 A） | `auxsft-const-seed1` | – / 25.59 / – | – | 200 |
  | 辅助 SFT，线性退火 30 步（实验 C） | `auxsft-linear30-seed{0,1,2}` | 47.27 / 50.10 / 49.71 | 49.02 | 40 / 40 / 40 |

  对照：标准 GRPO 均值 48.83（50 / 70 / 30），SFT + GRPO 均值 50.94（10 / 10 / 10）。
- **代码**：`--sft-all-wrong`、`--sft-weight`、`--sft-schedule {linear,constant,cutoff}`、`--sft-steps`（用户写，Claude review 过，提交 `ed5666e`）。实验 B（`cutoff`，前 30 步）没有跑。
- **之前的假设已被推翻**：引导式失败不是因为"同组 7 条错误回答被压低"。实验 A 去掉了这一点，结果不变。问题是全程持续给示范，具体机制还没有直接验证。
- **结论**：示范适合启动，要及时撤掉；先 SFT 再 GRPO 最好；各方法的最终准确率差距不足以下定论。SFT + GRPO 多用了约 3% 算力和 1073 道题的解答，报告里已注明。
- **W&B**：2026-12-23 凌晨已上传 50 条，之前各节的待同步记录都已完成。实验 C seed 0、2 的两条（`20261223_104234`、`_111745`）还没上传，运行 `bash outputs/sync_wandb.sh` 即可，脚本会跳过已同步的和冒烟测试。
- **服务器**：没有任务在跑。`sft-seed0`、`sft-seed2` 的模型只在服务器数据盘上，释放实例前要先决定要不要留。
- **待做**：打包提交（报告转 PDF，`test_and_make_submission.sh` 生成 code.zip）。没有计划中的新实验。
