# verl 项目讲解（中文）

> 本文档面向想系统理解 verl 源码的学习者，讲清楚 verl 的设计思想、整体架构、核心抽象、一次 RL 训练的完整数据流，以及如何上手运行与阅读源码。
> 术语保留英文（如 DataProto、FSDP、rollout），叙述用中文。

---

## 一、verl 是什么

**verl**（Volcano Engine Reinforcement Learning）是字节跳动 Seed 团队发起、社区共同维护的**大语言模型（LLM）强化学习训练库**，是论文 **HybridFlow: A Flexible and Efficient RLHF Framework**（EuroSys 2025, arXiv:2409.19256）的开源实现。

它要解决的核心问题是：**LLM 的 RL（如 RLHF / PPO / GRPO）训练流程极其复杂**——一轮迭代里要同时用到：

- **推理引擎**（vLLM / SGLang）做高速采样生成（rollout）；
- **训练引擎**（FSDP / Megatron）做前向反向更新；
- **多个模型角色**（actor、critic、reference、reward model）协同；
- **多种并行**（数据并行 DP、张量并行 TP、流水并行 PP、专家并行 EP、序列并行 SP）。

verl 的价值在于：**让你用几行代码描述 RL 算法的"数据流"，而把"在几百张 GPU 上怎么切分、怎么通信、怎么调度"这件事隐藏在框架里。**

---

## 二、核心设计思想：HybridFlow（混合控制器）

这是理解 verl 的**总钥匙**。传统分布式框架要么是：

- **单控制器（single-controller）**：一个中心进程指挥全局，编程简单但容易成为瓶颈；
- **多控制器（multi-controller / SPMD）**：每个进程跑同样的代码（如 `torchrun`），高效但写复杂算法逻辑很痛苦。

**verl 的做法是两者混合：**

```
┌─────────────────────────────────────────────────────────────┐
│  控制流（control flow）= RL 算法逻辑                          │
│  单控制器：一个 driver 进程（RayPPOTrainer）顺序地写算法      │
│  "生成 → 算奖励 → 算优势 → 更新 actor/critic"                │
│  ——你读到的就是干净的 Python 串行代码                         │
└───────────────────────────┬─────────────────────────────────┘
                            │  通过 DataProto + @register 分发
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  计算流（computation）= 模型前向/反向/生成                    │
│  多控制器：每个 Worker 是一组 SPMD 进程，跑在各自的 GPU 上    │
│  实际的张量并行、流水并行都发生在这一层                       │
└─────────────────────────────────────────────────────────────┘
```

> **一句话总结：** driver 上你写的是"单机串行的算法伪代码"，框架自动把每一步**散射（dispatch）**到一组 GPU worker 上并行执行，再把结果**收集（collect）**回来。算法逻辑与分布式细节彻底解耦。

---

## 三、五大核心抽象

要读懂 verl，掌握这五个概念就够了。它们分别对应几个关键文件：

### 1. `DataProto` —— 全局统一的数据载体
**文件：`verl/protocol.py`**

driver 与 worker 之间传递的所有批数据都是 `DataProto`。它本质上是：

```
DataProto = TensorDict（批量张量，如 input_ids/attention_mask/log_probs/advantages）
          + meta_info（dict，附带的标量/配置信息）
          + non_tensor_batch（numpy 数组，如多模态输入、uid）
```

关键能力：它知道如何把自己 **`chunk`（切分）/ `concat`（拼接）/ `pad`（补齐）**，所以框架能自动把一个大 batch 切成 N 份发给 N 个 GPU，再把结果拼回来。**几乎每个 worker 方法的入参和返回值都是 `DataProto`。**

### 2. `@register` 分发装饰器 —— 声明"怎么切、怎么收"
**文件：`verl/single_controller/base/decorator.py`**

Worker 的每个方法上都有一个装饰器，声明这个方法被调用时数据如何在 worker 组内分发：

```python
@register(dispatch_mode=Dispatch.ONE_TO_ALL)        # 广播：每个 rank 收到完整数据（如初始化模型）
def init_model(self): ...

@register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
def update_actor(self, data: DataProto): ...          # 按设备网格切分数据并行计算
```

常见 dispatch 模式：

| 模式 | 含义 |
|------|------|
| `ONE_TO_ALL` | 广播，每个 rank 拿到相同的完整输入（典型：初始化、加载权重） |
| `DP_COMPUTE_PROTO` | 把 `DataProto` 按数据并行切分到各 rank，结果再拼回 |
| `ALL_TO_ALL` | 全量传给每个 rank，自行处理 |
| `make_nd_compute_dataproto_dispatch_fn(mesh_name=...)` | 面向 n 维设备网格（DP×TP×PP）的切分，最常用 |

> **精髓：** driver 只"调用一次"方法，散射 + 并行执行 + 收集结果全部由装饰器透明完成。

### 3. `Worker` / `WorkerGroup` / `ResourcePool` —— 把代码铺到 GPU 上
**目录：`verl/single_controller/{base,ray}/`**

- **`Worker`**：单个工作进程的逻辑（如何加载模型、如何前向）。
- **`RayWorkerGroup`**：把一个 `Worker` 子类用 Ray 在一组 GPU（`ResourcePool`）上实例化成 SPMD 进程组。driver 在 group 对象上调方法，分发/收集自动发生。
- **`ResourcePoolManager`**：管理 GPU 资源池，决定哪些角色放在哪些 GPU 上（支持 colocate 共享，也支持独立资源池）。

### 4. `Role` —— RL 里的"角色"
**文件：`verl/trainer/ppo/utils.py`**

```python
class Role(Enum):
    Actor = 0           # 被训练的策略模型
    Rollout = 1         # 采样生成
    ActorRollout = 2    # actor + rollout 合一（hybrid engine）
    Critic = 3          # 价值网络（PPO/GAE 才需要）
    RefPolicy = 4       # 参考模型（算 KL 散度）
    RewardModel = 5     # 奖励模型
    ActorRolloutRef = 6 # actor + rollout + ref 三合一（最常见，省显存）
    TeacherModel = 8    # 蒸馏用的教师模型
```

`main_ppo.py` 里的 `TaskRunner` 负责把 **每个 Role → 对应的 Worker 类 → 对应的资源池** 映射起来。

### 5. `RayPPOTrainer` —— RL 训练主循环
**文件：`verl/trainer/ppo/ray_trainer.py`**

driver 端的"大脑"，两个关键方法：

- **`init_workers()`**：根据 role 映射，把各 worker group 创建到资源池上。
- **`fit()`**：就是那段"单机串行的算法伪代码"——完整的 RL 训练循环（见下一节）。

而**算法的数学核心**在 **`verl/trainer/ppo/core_algos.py`**：所有优势估计（advantage）和损失函数都在这里，**新增 RL 算法主要改这个文件**。

---

## 四、一次完整的 RL 训练数据流（以 GRPO/PPO 为例）

这是 `RayPPOTrainer.fit()` 里每个 step 实际发生的事，读懂它就读懂了 verl 的主线：

```
 ① 取一批 prompts ──────────────────── 从 dataloader 拿 batch
        │
 ② 生成回答（rollout）──────────────── actor_rollout_wg.generate_sequences()
        │                               用 vLLM/SGLang 高速采样，每个 prompt 采 n 条
        │                               （GRPO 的 group 就来自这 n 条）
        │
 ③ batch.repeat(n) + union(生成结果) ── 把 prompt 复制 n 份对齐 response
        │
 ④ 计算 reward ─────────────────────── 规则奖励（reward_score/）或 reward model
        │                               extract_reward() → token_level_scores
        │
 ⑤ 重算 old_log_probs ──────────────── actor 对采样结果重新前向（PPO 的"旧策略"锚点）
        │                               （bypass 模式下直接用 rollout 的 log_probs）
        │
 ⑥ 算 ref_log_prob（可选）──────────── reference 模型前向，用于 KL 惩罚
        │
 ⑦ 算 values（仅 PPO/GAE）─────────── critic 前向，得到状态价值
        │
 ⑧ apply_kl_penalty（可选）─────────── 把 KL 罚项并入 token_level_rewards
        │
 ⑨ compute_advantage() ─────────────── 按 adv_estimator 算优势（GAE/GRPO/RLOO…）
        │
 ⑩ update_critic（仅 PPO）──────────── critic_wg.update_critic()
        │
 ⑪ update_actor ───────────────────── actor_rollout_wg.update_actor()  ← 真正的策略更新
        │
 ⑫ 收尾 ────────────────────────────── 记录 metrics、定期 validation、保存 checkpoint
```

**GRPO 与 PPO 的关键区别**：GRPO 没有 critic（步骤⑦⑩跳过），它用"同一个 prompt 的 n 条回答的组内相对得分"来当优势基线；PPO 则用 critic 估计的 value 做 GAE。这个分叉就由配置项 `algorithm.adv_estimator` 控制。

---

## 五、三大可插拔后端体系

verl 的"灵活"体现在三个维度都可以换后端，通过配置切换：

### 1. 训练后端（怎么做前向反向）
**目录：`verl/workers/engine/`**，由 `config.*.strategy` 选择：

| strategy | 说明 |
|----------|------|
| `fsdp` / `fsdp2` | PyTorch 原生全分片数据并行，**推荐 `fsdp2`**（吞吐/显存更优，可配 torch.compile） |
| `megatron` | Megatron-LM，支持 TP/PP/EP，**大模型（如 671B MoE）首选** |
| `torchtitan` / `veomni` / `automodel` / `mindspeed` | 其它训练引擎集成 |

统一入口是 `verl/workers/engine_workers.py` 里的 `ActorRolloutRefWorker` 和 `TrainingWorker`（critic），它们根据 strategy 派发到对应引擎。

### 2. Rollout / 推理后端（怎么高速生成）
**目录：`verl/workers/rollout/`**，由 `config.actor_rollout_ref.rollout.name` 选择：

- `vllm_rollout`（vLLM，需 ≥0.8.2）
- `sglang_rollout`（SGLang，多轮 agentic RL、VLM RLHF 强）
- `hf_rollout`（HuggingFace 原生，慢，主要用于对齐验证）
- `trtllm_rollout`（TensorRT-LLM）
- `replica.py` / `llm_server.py`：server 化与异步 rollout

> **3D-HybridEngine**：actor（训练）和 rollout（推理）默认**共享同一批 GPU**（`hybrid_engine=true`）。训练态和生成态之间会对模型权重做 **resharding**（重新切分），避免在显存里存两份模型——这是 verl 高吞吐的关键之一。

### 3. Reward 体系（怎么打分）
**目录：`verl/workers/reward_manager/`**（`registry.py` 注册 `naive`/`dapo`/`prime`/`batch`）

- **函数式奖励（可验证奖励）**：`verl/utils/reward_score/` 下按数据集放规则打分器（数学答案校验、代码执行通过率等）。
- **模型式奖励**：用 `RewardModel` 角色加载奖励模型打分。

---

## 六、支持的 RL 算法

通过 `algorithm.adv_estimator` 一个配置项切换，定义在 `core_algos.py` 的 `AdvantageEstimator`：

`gae`(PPO)、`grpo`、`reinforce_plus_plus`、`reinforce_plus_plus_baseline`、`remax`、`rloo`、`opo`、`grpo_passk`、`gpg`、`gdpo`、以及向量化版本 `rloo_vectorized`/`grpo_vectorized`、`optimal_token_baseline` 等。

更多算法变体（DAPO、PRIME、SPPO、GSPO 等）以 **recipe** 形式存放在 `recipe/` 子模块（仓库 `verl-project/verl-recipe`）。

---

## 七、目录结构速查

```
verl/
├── protocol.py              ★ DataProto：全局数据载体
├── base_config.py             配置基类
├── single_controller/       ★ HybridFlow 控制器层
│   ├── base/
│   │   ├── decorator.py     ★ @register 分发装饰器（dispatch 模式）
│   │   ├── worker.py          Worker 基类
│   │   └── worker_group.py    WorkerGroup 基类
│   └── ray/base.py            RayWorkerGroup（Ray 实现）
├── trainer/                 ★ 训练入口与主循环
│   ├── main_ppo.py          ★ RL 入口（TaskRunner：role→worker→资源池）
│   ├── sft_trainer.py         SFT 入口（torchrun 启动）
│   ├── config/              ★ Hydra 配置（yaml + dataclass）
│   └── ppo/
│       ├── ray_trainer.py   ★ RayPPOTrainer.fit() 主循环
│       └── core_algos.py    ★ 优势估计 + 损失函数（加算法改这里）
├── workers/                 ★ 计算层
│   ├── engine_workers.py    ★ 统一的 actor/critic worker
│   ├── engine/                训练后端：fsdp/megatron/torchtitan/...
│   ├── rollout/               生成后端：vllm/sglang/hf/trtllm
│   ├── reward_manager/        奖励管理器
│   └── config/                各角色的 dataclass 配置
├── models/                    模型定义与权重转换（mcore = Megatron）
├── utils/
│   ├── device.py            ★ 设备无关 API（CUDA/ROCm/NPU 通用）
│   ├── dataset/               数据集与 collate
│   └── reward_score/          可验证奖励打分器
└── experimental/             孵化中功能：agent_loop / fully_async_policy 等
```

---

## 八、配置系统（Hydra）

RL 配置是 **Hydra YAML**，主文件 `verl/trainer/config/ppo_trainer.yaml`（Megatron 版 `ppo_megatron_trainer.yaml`），由子目录（`actor/`、`critic/`、`rollout/`、`engine/`、`algorithm/`、`data/`…）组合而成，背后是 `config.py` 里的 dataclass。

命令行可直接覆盖任意层级，例如 `actor_rollout_ref.actor.strategy=fsdp2`。

> ⚠️ **重要**：`verl/trainer/config/_generated_*.yaml` 是**自动生成**的（由 `scripts/generate_trainer_config.sh`，对应 pre-commit 钩子 `autogen-trainer-cfg`）。**不要手改**这些文件；改了 dataclass 或组件 yaml 后要重新生成，否则 CI 会失败。

---

## 九、如何运行

```bash
# 安装（Python ≥3.10，推荐 uv + py3.12），按 rollout 后端选 extra：
pip install -e .[test,vllm]      # 或 .[test,sglang]

# —— RL 训练（PPO/GRPO）：Hydra 入口 + 配置覆盖 ——
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.rollout.name=vllm \
    data.train_files=... data.val_files=...
# 现成的启动脚本在 examples/<algo>_trainer/*.sh（如 examples/grpo_trainer/）

# —— SFT（监督微调）：用 torchrun，不走 Ray ——
torchrun --standalone --nnodes=1 --nproc_per_node=N \
    -m verl.trainer.sft_trainer ...

# —— 算法 recipe（DAPO/PRIME/GSPO 等）在子模块里 ——
git submodule update --init --recursive recipe
```

---

## 十、源码阅读建议路径

如果你想由浅入深读懂 verl，建议按这个顺序：

1. **`verl/protocol.py`** —— 先理解 `DataProto`，所有数据都是它。
2. **`verl/trainer/main_ppo.py`** —— 看 `TaskRunner` 怎么把 role 映射到 worker 和资源池。
3. **`verl/trainer/ppo/ray_trainer.py` 的 `fit()`** —— 通读一遍主循环，对照本文第四节的数据流。
4. **`verl/single_controller/base/decorator.py`** —— 理解 `@register` 怎么把一次调用散射到多卡。
5. **`verl/trainer/ppo/core_algos.py`** —— 看 GAE / GRPO 的优势和损失具体怎么算。
6. **`verl/workers/engine_workers.py`** —— 看 actor/critic worker 怎么根据 strategy 派发到训练引擎。
7. 最后按需深入 `workers/rollout/`（生成）、`workers/engine/`（训练后端）。

> 配合 `examples/grpo_trainer/` 里的一个 `.sh` 脚本，把配置项和代码对应起来，理解会非常快。

---

## 参考

- 论文：[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)（EuroSys 2025）
- 官方文档：https://verl.readthedocs.io/en/latest/
- 代码仓库：https://github.com/verl-project/verl
- 项目内贡献规范：[`AGENTS.md`](AGENTS.md)、[`CONTRIBUTING.md`](CONTRIBUTING.md)
