# Changes to upstream veRL

This directory vendors [veRL](https://github.com/volcengine/verl) (version
`0.8.0.dev`, Apache-2.0; see `LICENSE` and `Notice.txt`) with a small set of
modifications needed for Watch-Think-Interact's recurrent, true-KV streaming
rollouts. An unmodified upstream wheel is **not** a drop-in replacement.

Upstream `tests/`, `examples/`, `docs/`, `docker/`, `scripts/`, and the
`.github/` CI configuration are not shipped here; refer to the upstream
repository for them.

Every modified upstream file carries a
`# Modified by Watch-Think-Interact authors, 2026.` notice at its top
(Apache-2.0 §4(b)); files added by WTI carry their own Apache-2.0 header.

## Modified / added files

All paths are relative to `verl/verl/`.

| File | Status | What it does for WTI |
| :--- | :--- | :--- |
| `workers/rollout/streaming_rollout.py` | added | True-KV HF streaming rollout backend (`rollout.name=streaming`): one local Qwen3-VL model per GPU, incremental KV-cache prefill per 1 s chunk, visual-window eviction, recall re-decision, and compact-memory re-prefill. Imports `thinkstream.models` / `thinkstream.data`. |
| `experimental/agent_loop/agent_loop.py` | modified | Session-sticky load balancing (`acquire_streaming_session` / `release_streaming_session`, `generate_streaming_turn`) so a whole trajectory stays on the server that owns its KV state, plus the recurrent multi-action batch keys (`sample_index`, `final_mask`). |
| `trainer/ppo/ray_trainer.py` | modified | Recurrent Stream-GDPO advantage computation (`_compute_recurrent_gdpo_advantages`: per-component group normalization, answer-segment and compact-memory credit assignment, `THINKSTREAM_HDPO_WEIGHTS`), reward/advantage metric logging, and validation-generation dumps. |
| `workers/fsdp_workers.py` | modified | Uses a full (non-sharded) FSDP state dict when `rollout.name=streaming` and `use_legacy_worker_impl != disable` (the default config uses `engine_workers`). |
| `trainer/ppo/core_algos.py` | modified | Clamps `batch_num_tokens` to at least 1 in `token-mean` `agg_loss` to prevent 0/0 on tiny smoke batches. |
| `utils/dataset/rl_dataset.py` | modified | Optionally preserves explicit per-video metadata (frame timestamps / fps) from dataset messages (`THINKSTREAM_PRESERVE_EXPLICIT_VIDEO_METADATA`) so RL prompts keep the same temporal anchors as SFT. |
| `trainer/main_ppo.py` | modified | Lets the launcher bound Ray resources (`THINKSTREAM_RAY_NUM_CPUS`, `THINKSTREAM_RAY_OBJECT_STORE_MEMORY`) on shared machines. |
| `workers/rollout/base.py` | modified | Registers the `("streaming", "async")` rollout mode, mapping it to `streaming_rollout.ServerAdapter`. |
| `workers/rollout/replica.py` | modified | Registers the `streaming` replica type (`StreamingReplica`, lazily imported) in `RolloutReplicaRegistry`. |
| `recurrent/__init__.py`, `recurrent/utils.py` | added | Recurrent multi-action batch helpers (see below). |

The small helper package `recurrent/` (`final_batch`, `reverse_indices`,
`compute_1D_grpo_advantage`) is used by the recurrent trainer path above.

## Notes

- The list was derived by locating the WTI-specific code paths in the vendored
  tree; it is a summary, not a line-by-line diff against an upstream commit.
- The `THINKSTREAM_*` environment-variable prefix and the `thinkstream` import
  name are inherited from the code base WTI builds on and are kept unchanged
  for compatibility.
- The WTI recipe that drives this runtime (agent loop, reward function, config,
  launcher) lives outside this directory in `thinkstream/rl/`.
