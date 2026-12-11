# Watch-Think-Interact (WTI)

[![AAAI-27](https://img.shields.io/badge/AAAI--27-Accepted-blue.svg)](https://aaai.org/conference/aaai/aaai-27/)
[![arXiv](https://img.shields.io/badge/arXiv-2609.37035-b31b1b.svg)](https://arxiv.org/abs/2609.37035)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation of **Watch-Think-Interact: Bootstrapping Long-Horizon Multi-Turn Streaming Video Reasoning with Reinforcement Learning** (**AAAI-27**, Main Technical Track).

**Authors:** Ziheng Huang<sup>1\*</sup>, Yicheng Bao<sup>1\*</sup>, Xueheng Li<sup>2\*</sup>, Zhenkun Gao<sup>1\*</sup>, Bangwei Liu<sup>1\*</sup>, Kunquan Li<sup>3</sup>, Yuxiang Shen<sup>2</sup>, Bangyan Li<sup>1</sup>, Xuejiao Wang<sup>1</sup>, Changbo Wang<sup>1</sup>, Gaoqi He<sup>1†</sup>

<sup>1</sup>East China Normal University &nbsp;&nbsp; <sup>2</sup>University of Science and Technology of China &nbsp;&nbsp; <sup>3</sup>Xiamen University  
<sup>\*</sup>Equal contribution &nbsp;&nbsp; <sup>†</sup>Corresponding author (`51275901129@stu.ecnu.edu.cn`, `gqhe@cs.ecnu.edu.cn`)

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#installation">Installation</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#training">Training</a> •
  <a href="#paper-to-code-mapping">Paper ↔ Code</a> •
  <a href="#citation">Citation</a>
</p>

---

## Overview

<p align="center">
  <img src="assets/wti_overview.png" width="100%" alt="Overview of Watch-Think-Interact">
</p>

Multi-turn streaming video reasoning requires answering asynchronous questions from observed video prefixes under a bounded online state. **Watch-Think-Interact (WTI)** couples:

- **Closed-Loop Streaming Inference**: Maintains a bounded active visual window and compact time-indexed natural-language memory; at each chunk, the policy decides whether to stay silent, answer, or selectively recall a past source-video interval and redecide at the same step.
- **WTI-82K**: 82,335 timed questions organized into 4,812 causally aligned multi-turn streaming trajectories covering Real-Time, Backward Tracing, and Proactive interactions.
- **Stream-GDPO**: Trajectory-level reinforcement learning over complete multi-turn streaming rollouts with separately normalized outcome, format, recall, and memory rewards.

### Main Results

| Model | StreamingBench | OVO-Bench (Overall) | OVO-RT | OVO-BT | OVO-FT | Video-MME | MLVU | LongVideoBench |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-VL-8B (Base) | 75.2 | 61.4 | 64.8 | 54.4 | 63.5 | 63.5 | 66.7 | 60.7 |
| **WTI-8B (Ours)** | **83.3** | **73.6** | **76.9** | **73.4** | **70.0** | **66.9** | **69.9** | **62.9** |

Numbers are those reported in the paper. This repository releases the **core WTI streaming inference and training algorithms** (masked trajectory SFT and Stream-GDPO); the WTI-82K dataset and pretrained checkpoints will be released on Hugging Face.

## Release Status

- [x] Core WTI streaming inference engine, masked trajectory SFT, and Stream-GDPO RL training
- [ ] WTI-82K dataset release (Hugging Face — coming soon)
- [ ] Pretrained WTI-8B SFT & Stream-GDPO checkpoints (coming soon)

> [!NOTE]
> **About the `thinkstream` name.** The Python package is named `thinkstream/` and configuration uses the `THINKSTREAM_*` environment-variable prefix. Both are inherited from the [ThinkStream](https://github.com/CASIA-IVA-Lab/ThinkStream) code base that WTI builds on and are intentionally kept unchanged for import and script compatibility — everything in this repository is the WTI implementation. Likewise, `verl/` is a vendored and modified copy of [veRL](https://github.com/volcengine/verl); the modifications are listed in [`verl/CHANGES.md`](verl/CHANGES.md).

---

## Repository Layout

```text
Watch-Think-Interact/
├── thinkstream/              # Core WTI package (name kept from the upstream code base)
│   ├── data/                 #   Streaming agent protocol, prompt/tool schema, position ids
│   ├── models/               #   True-KV streaming inference engine, agent loop, recall retrieval
│   ├── sft/                  #   Masked trajectory SFT (data processor, losses, trainer)
│   ├── trainer/              #   Rewards, outcome matching, GDPO advantage aggregation
│   └── rl/                   #   Stream-GDPO recipe for veRL (agent loop, reward fn, config, launcher)
├── verl/                     # Vendored, modified veRL runtime (see verl/CHANGES.md)
├── scripts/
│   ├── build_verl_parquet.py # Convert trajectory JSONL into veRL RLHFDataset parquet
│   ├── run_sft_rl.sh         # End-to-end SFT -> Stream-GDPO launcher
│   ├── sft_trajectory.sh     # Masked trajectory SFT launcher
│   └── grpo_train_verl.sh    # Stream-GDPO launcher
├── tests/                    # Unit tests: protocol, rewards, GDPO advantages, rollouts, SFT/RL
├── .env.example              # Environment variable template
├── NOTICE                    # Third-party attributions and licenses
├── pyproject.toml
└── requirements.txt          # Pinned versions used for the paper experiments
```

---

## Installation

**Requirements**

| | |
| :--- | :--- |
| OS / Python | Linux, Python 3.10+ (3.12 used for the paper experiments) |
| GPU | NVIDIA GPUs with CUDA 12.x. The default launchers assume **8 GPUs** (`NPROC=8`); 8 × 80 GB is the recommended configuration for full training. Fewer GPUs work by lowering `NPROC` (see the smoke test below). |
| Base model | [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) |

```bash
git clone https://github.com/Khadgar123/Watch-Think-Interact.git
cd Watch-Think-Interact

python -m venv /path/to/envs/wti && source /path/to/envs/wti/bin/activate

# 1) PyTorch first, using the build that matches your CUDA version
#    (see https://pytorch.org/get-started/locally/).
pip install torch==2.8.0 torchvision==0.23.0

# 2) Pinned dependencies (transformers 4.57 / vLLM / Ray / DeepSpeed ...).
pip install -r requirements.txt

# 3) flash-attn compiles against the torch installed in step 1, so it is
#    installed separately and without build isolation.
pip install flash-attn==2.8.3 --no-build-isolation

# 4) The WTI package (imported as `thinkstream`) and the modified veRL runtime.
pip install -e .
pip install -e ./verl
```

Step 4 can be replaced by `export PYTHONPATH="$PWD:$PWD/verl:$PYTHONPATH"` if you prefer not to install the two packages; `scripts/grpo_train_verl.sh` exports the same `PYTHONPATH` itself.

`requirements.txt` is the single source of truth for versions; `pyproject.toml` only declares loose bounds. The veRL runtime **must** be the vendored `./verl` tree — an upstream wheel is not equivalent. Because that runtime pins `numpy<2`, `opencv-python-headless` is kept below 4.12.

**Paths.** Every launcher works with plain environment variables. To persist them, copy the template and uncomment the lines you need (`.env.local` is git-ignored and sourced automatically by every launcher):

```bash
cp .env.example .env.local
```

All entries in `.env.example` are commented-out examples, so an unedited copy changes nothing. Precedence is **command line / exported environment > `.env.local` > built-in defaults**.

| Variable | Meaning |
| :--- | :--- |
| `THINKSTREAM_DATA_ROOT` | Root of the constructed training data (`frames/`, `final/`, `rendered/`) |
| `THINKSTREAM_BENCHMARK_ROOT` | Root that relative `video_path` entries of a source-video manifest resolve against (the name is historical) |
| `THINKSTREAM_BASE_MODEL` | Path or hub id of Qwen3-VL-8B-Instruct |
| `THINKSTREAM_OUTPUT_ROOT`, `THINKSTREAM_RUNTIME_ROOT` | Checkpoints / logs, and Ray + HF runtime caches |

---

## Quick Start

### Code-only verification (no weights, no data, no GPU)

The unit tests cover the streaming protocol, rewards, GDPO advantages, rollout logic, and SFT/RL components with stub models and synthetic inputs. They need neither model weights nor any dataset:

```bash
pip install pytest pytest-asyncio
pytest tests -q
```

### Smoke test of the RL stack

A full SFT or Stream-GDPO run additionally requires **prepared WTI-82K training trajectories and 2 fps video frames** (a prepared `THINKSTREAM_DATA_ROOT` containing `frames/`, `final/`, and `rendered/`) and **local model weights** (Qwen3-VL-8B-Instruct, and an SFT checkpoint for RL). Once those exist, the command below runs two Stream-GDPO steps on tiny rollouts to verify the whole stack (data → true-KV rollout → rewards → GDPO update) before committing to a full run. The base model can stand in for the SFT checkpoint when you only want to test the plumbing.

```bash
THINKSTREAM_DATA_ROOT=/path/to/wti_data \
LLM=/path/to/sft_checkpoint \
NPROC=1 MAX_CHUNKS=8 BATCH_SIZE=1 GROUP_SIZE=2 MAX_STEPS=2 \
RUN_NAME=wti-smoke \
bash scripts/grpo_train_verl.sh
```

---

## Training

### End-to-end: masked SFT → Stream-GDPO

```bash
THINKSTREAM_DATA_ROOT=/path/to/wti_data \
BASE_MODEL=/path/to/Qwen3-VL-8B-Instruct \
bash scripts/run_sft_rl.sh
```

The launcher expects `rendered/trajectory/train_sft_trajectory.jsonl` and `val_trajectory.jsonl` under the data root, runs SFT, picks the best / latest checkpoint, and starts Stream-GDPO from it. Use `RUN_SFT=0 SFT_CKPT=/path/to/ckpt` to skip straight to RL, or `RUN_RL=0` to stop after SFT.

### Stage by stage

```bash
# Stage 1 — masked trajectory SFT
THINKSTREAM_DATA_ROOT=/path/to/wti_data \
LLM=/path/to/Qwen3-VL-8B-Instruct \
bash scripts/sft_trajectory.sh

# Stage 2 — Stream-GDPO from the SFT checkpoint
THINKSTREAM_DATA_ROOT=/path/to/wti_data \
LLM=/path/to/sft_checkpoint \
bash scripts/grpo_train_verl.sh
```

Key RL defaults (identical in both entry points; override through environment variables):

| Variable | Default | Meaning |
| :--- | :---: | :--- |
| `NPROC` | 8 | GPUs per node |
| `BATCH_SIZE` / `GROUP_SIZE` | 4 / 8 | Videos (prompts) per step / rollouts per video (group size *G*) |
| `MAX_CHUNKS` | 420 | Max 1-second chunks per rollout (recurrent mode) |
| `MAX_ACTION_TOKENS` | 256 | Generation cap for a watch / answer / recall action |
| `MAX_COMPRESS_ACTION_TOKENS` | 1536 | Generation cap for a compact-memory update |
| `TP_SIZE` | 1 | Must be 1: the streaming rollout hosts one full model per GPU |
| `LR` | 5e-7 | Actor learning rate |

SFT logs to the console only by default; set `REPORT_TO=wandb` to enable Weights & Biases. The RL launcher enables wandb automatically when a wandb login is present. The header of each launcher documents every supported variable.

### Paper Hyperparameters vs. Launcher Defaults

The launcher defaults are a **lightweight, conservative configuration** (small batch, low learning rate) chosen so that a first run is stable and fits modest hardware. They are **not** the values in the paper's *Implementation Details*. The table lists every difference; each paper value is one environment variable away.

| Setting | Paper | Launcher default | To use the paper value |
| :--- | :---: | :---: | :--- |
| SFT learning rate | 1e-5 | 2e-5 | `LR=1e-5` (`scripts/sft_trajectory.sh`) |
| RL prompt batch size | 64 | 4 | `BATCH_SIZE=64` |
| RL rollouts per prompt | 4 | 8 | `GROUP_SIZE=4` |
| RL actor learning rate | 1e-5 | 5e-7 | `LR=1e-5` (`scripts/grpo_train_verl.sh`) |
| PPO clip (ε_low, ε_high) | (0.2, 0.28) | (0.2, 0.2) | `CLIP_RATIO_LOW=0.2 CLIP_RATIO_HIGH=0.28` |
| Advantage credit assignment | trajectory-level component-wise advantage | `question` (per-question segment credit mixed with the trajectory-level term) | `THINKSTREAM_CREDIT_ASSIGNMENT=global_gdpo` |
| RL epochs / vision encoder | 1 / frozen | 1 / frozen | — (already identical) |

Paper-setting commands:

```bash
# Masked SFT with the paper learning rate
LR=1e-5 THINKSTREAM_DATA_ROOT=/path/to/wti_data LLM=/path/to/Qwen3-VL-8B-Instruct \
bash scripts/sft_trajectory.sh

# Stream-GDPO with the paper setting (8 GPUs)
BATCH_SIZE=64 GROUP_SIZE=4 LR=1e-5 CLIP_RATIO_LOW=0.2 CLIP_RATIO_HIGH=0.28 \
THINKSTREAM_CREDIT_ASSIGNMENT=global_gdpo \
THINKSTREAM_DATA_ROOT=/path/to/wti_data LLM=/path/to/sft_checkpoint \
bash scripts/grpo_train_verl.sh
```

Notes:

- `BATCH_SIZE=64` on 8 GPUs runs 8 concurrent true-KV rollout streams per GPU and needs correspondingly more GPU memory than the default.
- In `scripts/run_sft_rl.sh`, `LR` is shared by both stages, so `LR=1e-5` applies the paper value to SFT and RL at once.
- **Reward weights.** The paper writes the trajectory advantage over four components with `w_out = w_fmt = 1` and two coefficients `λ_tool`, `λ_mem`. The released code uses five keys with defaults `outcome=1.0, answer_decision=0.5, format=0.1, recall_answer=0.5, compress_quality=0.3` (see the mapping below). They can be changed with `THINKSTREAM_HDPO_WEIGHTS="outcome=1.0,answer_decision=0.5,format=1.0,recall_answer=0.5,compress_quality=0.3"`.

---

## Paper-to-Code Mapping

| Paper | Code | Key parameters |
| :--- | :--- | :--- |
| Closed-loop streaming inference (watch → think → silent / answer / recall) | `thinkstream/models/agent_loop.py`, `thinkstream/data/agent_protocol.py` | 1 s chunks, 2 frames per chunk |
| Bounded active visual window with true KV-cache eviction | `thinkstream/models/inference.py` (`StreamingWindowInferenceEngine`), `verl/verl/workers/rollout/streaming_rollout.py` | `THINKSTREAM_VISUAL_WINDOW_CHUNKS` |
| Compact time-indexed memory | Called **`compress`** in the code: `MemoryState` in `thinkstream/models/agent_loop.py`; compact-memory updates are the `compress` actions | `THINKSTREAM_COMPACT_MEMORY_MIN_NEW_CHUNKS` / `..._MAX_NEW_CHUNKS`, `MAX_COMPRESS_ACTION_TOKENS` |
| Selective recall of a past interval, then re-decision at the same step | `thinkstream/models/retrieval.py` (`TimeRangeRetriever`), recall tool schema in `thinkstream/data/agent_protocol.py` | — |
| Masked trajectory SFT | `thinkstream/sft/` (`data_processor.py`, `losses.py`, `trainer.py`), `scripts/sft_trajectory.sh` | `CLASS_LOSS_TARGET_RATIOS`, `MODEL_MAX_LENGTH` |
| Stream-GDPO: trajectory-level rollouts | `thinkstream/rl/streaming_agent_loop.py`, `thinkstream/rl/run_thinkstream_grpo.sh`, `thinkstream/rl/configs/thinkstream_grpo.yaml` | `THINKSTREAM_RECURRENT_MODE=recurrent`, `GROUP_SIZE` |
| Stream-GDPO: component-wise group normalization `(R − μ) / (σ + ε)` | `_compute_recurrent_gdpo_advantages` in `verl/verl/trainer/ppo/ray_trainer.py` (production path); `thinkstream/trainer/gdpo_advantage.py` holds CPU-testable reference helpers and default weights | `THINKSTREAM_RECURRENT_ADVANTAGE_MODE=gdpo_hdpo`, `THINKSTREAM_CREDIT_ASSIGNMENT`, `THINKSTREAM_HDPO_WEIGHTS` |
| ① Outcome reward (answer correctness) | `compute_score` in `thinkstream/rl/thinkstream.py`, `thinkstream/trainer/outcome_match.py` | key `outcome` (1.0) |
| ① (cont.) Causal response timing | `compute_answer_decision_reward` in `thinkstream/trainer/rewards.py` | key `answer_decision` (0.5) |
| ② Format reward | `compute_format_reward` in `thinkstream/trainer/rewards.py` | key `format` (0.1) |
| ③ Recall reward | recall scoring inside `compute_score` | key `recall_answer` (0.5) |
| ④ Memory reward | `_score_compress_memory_update` in `thinkstream/rl/thinkstream.py` | key `compress_quality` (0.3) |

The numbers in parentheses are the default component weights from `THINKSTREAM_HDPO_WEIGHTS`.

**What the code actually optimizes.** The released reward has **five** keys, each normalized separately within its rollout group: `outcome`, `answer_decision`, `format`, `recall_answer`, `compress_quality`. The paper describes four components; response timing, which the paper folds into the outcome verifier, is scored in the code as the separate `answer_decision` key. Positive `answer_decision`, `format`, and `compress_quality` values are gated by answer correctness, so a wrong answer cannot be rescued by timing or format. Default weights differ from the paper's notation (`format` is 0.1 rather than 1); see [Paper Hyperparameters vs. Launcher Defaults](#paper-hyperparameters-vs-launcher-defaults).

**Naming.** Wherever the code says `compress` / `compress_quality` / "compression", the paper says *compact memory* / *memory reward*; `GRPO` in script names (`grpo_train_verl.sh`) is historical — the default advantage estimator is Stream-GDPO.

---

## Citation

If you find this work useful in your research, please cite:

```bibtex
@inproceedings{huang2027wti,
  title     = {Watch-Think-Interact: Bootstrapping Long-Horizon Multi-Turn Streaming Video Reasoning with Reinforcement Learning},
  author    = {Huang, Ziheng and Bao, Yicheng and Li, Xueheng and Gao, Zhenkun and Liu, Bangwei and Li, Kunquan and Shen, Yuxiang and Li, Bangyan and Wang, Xuejiao and Wang, Changbo and He, Gaoqi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## License

Released under the [MIT License](LICENSE). The vendored `verl/` directory remains under its own Apache-2.0 license (`verl/LICENSE`, `verl/Notice.txt`); modified files are marked and listed in [`verl/CHANGES.md`](verl/CHANGES.md). Third-party attributions are collected in [`NOTICE`](NOTICE).

## Acknowledgments

This codebase builds upon open-source components from [veRL](https://github.com/volcengine/verl), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), and [ThinkStream](https://github.com/CASIA-IVA-Lab/ThinkStream). The recurrent multi-action rollout interface follows [MemAgent](https://github.com/BytedTsinghua-SIA/MemAgent) and [ReMemR1](https://arxiv.org/abs/2509.23040). We thank the respective authors for making their work publicly available.
