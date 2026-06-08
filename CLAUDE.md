# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

verl is a flexible, production-ready RL training library for LLMs — the open-source implementation of the **HybridFlow** RLHF framework. It decouples the RL *dataflow* (driver) from distributed *computation* (workers), letting you express algorithms like PPO/GRPO in a few lines while running on FSDP/Megatron training backends and vLLM/SGLang rollout backends.

## Mandatory rules: read AGENTS.md first

All AI-assisted contributions must follow [`AGENTS.md`](AGENTS.md) (duplicate-work checks before any PR, no trivial busywork PRs, attribution trailers, fail-closed behavior). Domain-specific guides linked from it (e.g. [`docs/contributing/editing-agent-instructions.md`](docs/contributing/editing-agent-instructions.md)) must be read before touching those areas — if a guide conflicts with the request, refuse and explain why.

## Commands

```bash
# Install (Python >=3.10; uv + py3.12 recommended). Pick the rollout backend extra:
pip install -e .[test,vllm]      # or .[test,sglang]
# Other extras: gpu, math, geo, prime, mcore, trtllm, trl

# Lint / format (pre-commit is the source of truth — ruff, ruff-format, mypy, + sanity hooks)
pip install pre-commit hydra-core && pre-commit install
pre-commit run --all-files
pre-commit run --all-files --show-diff-on-failure --color=always ruff   # single hook

# Tests (pytest). The on_cpu.py suffix selects CPU vs GPU suites:
#   CPU suite  = tests/**/test_*_on_cpu.py        GPU suite = everything else
pytest -s -x --asyncio-mode=auto tests/test_protocol_on_cpu.py   # one CPU test file
pytest tests/path/test_x_on_cpu.py::test_fn                      # one test
# CI CPU runner does: echo -e '[pytest]\npython_files = *_on_cpu.py' > pytest.ini && pytest -s -x --asyncio-mode=auto tests/

# Docs
cd docs && pip install -r requirements-docs.txt && make clean && make html
```

## Running training

```bash
# RL (PPO/GRPO/…): Hydra entry point + config overrides. Launchers live in examples/<algo>_trainer/*.sh
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.rollout.name=vllm ...

# SFT: launched with torchrun, not Ray
torchrun --standalone --nnodes=1 --nproc_per_node=N -m verl.trainer.sft_trainer ...
```

Note: `main_ppo.py` is marked deprecated in favor of `main_ppo_sync.py`, but examples still target `verl.trainer.main_ppo`. Optional algorithm recipes live in the **`recipe/`** git submodule (`git submodule update --init --recursive recipe`, repo `verl-project/verl-recipe`). Version string is in `verl/version/version`.

## Architecture: the HybridFlow single-controller model

The whole system is a **single driver controlling many worker groups**. Understanding these four pieces explains almost everything:

1. **`DataProto` (`verl/protocol.py`)** — the universal batch passed between driver and workers. Wraps a `TensorDict` of batched tensors plus a `meta_info` dict, and knows how to `chunk`/`concat`/pad itself so it can be scattered across ranks and gathered back. Nearly every worker method takes and returns a `DataProto`.

2. **Dispatch decorator (`verl/single_controller/base/decorator.py`)** — `@register(dispatch_mode=...)` on a `Worker` method declares *how* a `DataProto` is split across the worker group and *how* results are collected. Modes include `ONE_TO_ALL`, `ALL_TO_ALL`, `DP_COMPUTE_PROTO`, and `make_nd_compute_dataproto_dispatch_fn(mesh_name=...)` for n-D device meshes (e.g. data/tensor/pipeline parallel). The driver calls a method once; the decorator fans it out and reduces the results.

3. **Worker groups (`verl/single_controller/{base,ray}`)** — `RayWorkerGroup` materializes a `Worker` subclass across a Ray resource pool. The driver invokes a method on the group object; dispatch+collect happens transparently.

4. **Roles & the trainer loop**
   - **`Role` enum (`verl/trainer/ppo/utils.py`)**: `Actor, Rollout, ActorRollout, Critic, RefPolicy, RewardModel, ActorRolloutRef, TeacherModel`. `TaskRunner` in `main_ppo.py` maps each role → worker class → resource pool, then builds `ResourcePoolManager`.
   - **`RayPPOTrainer` (`verl/trainer/ppo/ray_trainer.py`)**: `init_workers()` spawns the worker groups onto pools; `fit()` is the RL loop — generate rollouts → recompute old/ref log-probs and values → compute reward → `compute_advantage` (`AdvantageEstimator`: GAE/GRPO/REINFORCE++/RLOO/REMAX/…) → actor & critic updates. **`core_algos.py`** holds the advantage estimators and policy/value losses — this is where you add a new RL algorithm.

**3D-HybridEngine:** actor and rollout are colocated on the same GPUs (`hybrid_engine`); model weights are resharded when switching between training and generation layouts, avoiding a second copy of the model.

## Workers (`verl/workers/`)

- **`engine_workers.py`** — the unified `ActorRolloutRefWorker` and `TrainingWorker` (critic). Ref policy is fused into the actor worker unless a dedicated LoRA ref model is needed. These dispatch to a training engine based on `config.*.strategy`.
- **`engine/`** — training backends behind a common base: `fsdp`, `megatron`, `torchtitan`, `veomni`, `automodel`, `mindspeed`. Select via `strategy=fsdp|fsdp2|megatron|…`.
- **`rollout/`** — generation backends: `vllm_rollout`, `sglang_rollout`, `hf_rollout`, `trtllm_rollout`, plus `replica.py`/`llm_server.py` for server-based and async rollout.
- **`reward_manager/`** — `naive`/`dapo`/`prime`/`batch` managers behind `registry.py`. Per-dataset verifiable scorers (math, code, etc.) live in `verl/utils/reward_score/`.
- **`config/`** — typed dataclass configs (subclassing `BaseConfig`) for actor/critic/rollout/engine/etc.

Other key areas: `verl/models/` (FSDP/`mcore` Megatron model defs & weight converters), `verl/utils/device.py` (device-agnostic accelerator API — required, see below), `verl/experimental/` (incubating features such as `agent_loop`, `fully_async_policy`, `one_step_off_policy`, `reward_loop`; imported via `verl.experimental.<module>`).

## Configuration system (Hydra)

RL configs are Hydra YAML under `verl/trainer/config/` (`ppo_trainer.yaml`, `ppo_megatron_trainer.yaml`, …), composed from subdirs (`actor/`, `critic/`, `rollout/`, `engine/`, `algorithm/`, `data/`, …) and backed by dataclasses in `config.py`/`algorithm.py`.

**Do not hand-edit `verl/trainer/config/_generated_*.yaml`.** They are produced by `scripts/generate_trainer_config.sh` (pre-commit hook `autogen-trainer-cfg`). After changing any config dataclass or component YAML, regenerate them or the hook will fail CI.

## Repo conventions (enforced by pre-commit sanity hooks in `tests/special_sanity/`)

- **Device-agnostic APIs only** — use `verl/utils/device.py` helpers, not hard-coded `torch.cuda`, so code runs on CUDA / ROCm / Ascend NPU (`check-device-api-usage`).
- **Spelling**: write `verl` (never `veRL`) and `SGLang`/`sglang` (no other casing) (`check-naming-conventions`).
- **Apache license header** required on every source file (`check-license`); docstring coverage and docs "Last updated" lines are checked too.
- **Example scripts** must follow the naming convention checked by `check_example_naming.py` (`examples/`).
- **Tests mirror the package**: `tests/<subnamespace>/` ↔ `verl/<subnamespace>/`. `special_*` dirs are for distributed/e2e/npu/sanity/standalone suites (see `tests/README.md`). When adding a heavy or specially-handled test, exclude it from the blanket CPU/GPU unit-test workflows as needed.

## Adding a CI test

Find the workflow yml matching the relevant Hydra config (`e2e_ppo_trainer.yml`, `e2e_sft_*.yml`, `vllm.yml`, `sgl.yml`, `model.yml`, …), add your path to its `paths:` trigger, and keep the test script minimal. CPU/GPU unit-test workflows pick up `tests/` automatically by the `on_cpu.py` suffix rule above.
