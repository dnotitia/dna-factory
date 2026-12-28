# AsyncGRPO

AsyncGRPO runs GRPO with generation decoupled from optimization. The student model trains on one GPU while an external vLLM server generates completions on another. Completions are consumed as they become available rather than in lockstep with optimizer updates.

The scope is intentionally narrow: text-only prompts and completions, full fine-tuning, and a single training process.

The implementation was verified on 8x B200 (sm100) using the repository's pinned dependencies: TRL 1.13.0, vLLM 0.28.0, and transformers 5.17.0. A twelve-step run reached a reward of 1.08, `reward_std` of 0.95, and `grad_norm` up to 1.49. Checkpointing and resume were also verified by resuming from step 6 and training to completion. Per-step weight synchronization took approximately 0.07 s.

The sections below document the configuration required for that run, including several settings whose defaults can otherwise fail silently.

## Entry point and configuration

AsyncGRPO uses the existing `grpo.py` entry point. Enable it either in YAML or from the command line:

```yaml
grpo_execution: async
```

```bash
python grpo.py \
  --config configs/GRPO/qwen3-0.6B-async.yaml \
  --grpo_execution async
```

The canonical example is `configs/GRPO/qwen3-0.6B-async.yaml`. AsyncGRPO has a separate defaults file, `configs/_defaults-AsyncGRPO.yaml`, so asynchronous scheduling parameters cannot affect ordinary synchronous GRPO behavior.

As elsewhere in the repository, CLI arguments override YAML values. `grpo.py` remains synchronous unless `grpo_execution` is explicitly set to `async`.

## Supported topology and exclusions

```text
training process + model + optimizer  ->  one training GPU
vLLM server                           ->  one separate generation GPU
```

Select the two GPUs using separate `CUDA_VISIBLE_DEVICES` settings. The assignments must not overlap. The vLLM server is an external process, not a second training process, so placing it on the training GPU causes both processes to contend for the same memory.

AsyncGRPO does not support DeepSpeed, FSDP, multiple training processes, evaluation runs, dynamic sampling, quantized models, PEFT, or a reward model hosted on a local GPU. `validate_async_args` in `dna_factory/async_grpo.py` rejects each of these configurations before loading the model or dataset.

The repository's general preference for DeepSpeed over FSDP applies only to training modes that support distributed execution. It does not imply DeepSpeed support for AsyncGRPO.

## vLLM server

Start vLLM on the GPU not used for training:

```bash
CUDA_VISIBLE_DEVICES=1 VLLM_SERVER_DEV_MODE=1 vllm serve dnotitia/Qwen3-0.6B \
  --logprobs-mode processed_logprobs \
  --weight-transfer-config '{"backend":"nccl"}' \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.9 \
  --max-model-len 16384
```

`VLLM_SERVER_DEV_MODE=1` is required. TRL's vLLM client calls `/pause`, `/resume`, `/init_weight_transfer_engine`, `/start_weight_update`, `/update_weights`, `/finish_weight_update`, `/get_world_size`, and `/server_info`; these routes are registered only in dev mode.

If another process on the same GPU changes its memory allocation while vLLM is starting, memory profiling can fail with:

```text
AssertionError: Error in memory profiling
```

To avoid this, pin the KV cache size explicitly, which bypasses profiling:

```text
--kv-cache-memory-bytes 34359738368
```

Keep `--gpu-memory-utilization 0.9`: since vLLM 0.34 the default is 1.0, which leaves no room for the weight-transfer buffers, and the first weight sync runs out of memory. If the GPU is shared, reduce it further, because vLLM checks available memory against this value before loading the model.

### Completion length must fit the server context

vLLM does not truncate requests whose requested output exceeds the available context. Instead, it returns HTTP 400:

```text
This model's maximum context length is 8192 tokens. However, you requested
8192 output tokens and your prompt contains 12 characters ...
```

TRL retries the request thirty times before the rollout-worker child exits. The resulting top-level error is only:

```text
RuntimeError: AsyncRolloutWorker child exited during init
```

with the underlying `ClientResponseError: 400, message='Bad Request'`. In one run, this consumed eleven minutes without completing a single training step.

Both of the following conditions therefore need to hold:

```text
--max-model-len  >=  longest prompt + max_completion_length
token_budget     >=  longest prompt + max_completion_length
```

`validate_completion_length_against_server` in `dna_factory/async_grpo.py` checks this at startup. It reads the server's `max_model_len` from `GET /v1/models`, using the same lookup as TRL's `VLLMClient.get_max_model_len`.

The validation:

- raises if `max_completion_length` is greater than or equal to `max_model_len`,
- warns if a non-null `token_budget` is smaller than `max_model_len`, and
- logs the remaining prompt headroom.

`setup_async_training_args` performs this check before loading the tokenizer, dataset, or model, turning an otherwise multi-minute failure into a startup-time error.

The server check is best-effort. Training is often launched before vLLM has finished loading, so the validation waits only through a few short retries. If the server is still unavailable, it logs that the check was skipped and continues, leaving TRL's own `wait_for_server_ready` to handle a server that never becomes ready.

## Token budget

`token_budget` limits the number of non-padding tokens packed into a single row of one forward pass. Short sequences can share a row, while long sequences occupy a row by themselves. This bounds peak memory independently of the number of samples consumed in a step.

If a sample itself exceeds the budget, it cannot fit into any row. TRL then drops the sample with a warning and continues training. Because this failure is easy to miss, `configs/_defaults-AsyncGRPO.yaml` sets:

```yaml
token_budget: null
```

When left null, TRL reads the vLLM server's `max_model_len` at training startup. This satisfies the required context invariant by construction and avoids hardcoding a value that becomes stale whenever the server is launched with a different `--max-model-len`.

A budget that is too small primarily hurts throughput rather than correctness. With `token_budget: 4096` and 2048-token completions, each row held only one sample. As a result, each step consumed four samples and covered only half of a generation group. Over twelve steps, only seven groups were trained.

After increasing the server context to 16384 and leaving `token_budget` null, approximately two samples fit per row, and the same twelve steps trained eleven groups.

`num_generations` still determines the groups used for reward normalization, but these groups may span optimizer updates. The batcher does not preserve generation-group boundaries, so per-step `reward_std` and `grad_norm` should not be expected to correspond one-to-one.

## Staleness

A completion may be generated using policy weights that predate the optimizer update that eventually consumes it. `RolloutQueueDataset` drops any sample whose staleness exceeds `max_staleness` and pulls the next available sample instead.

Monitor:

```text
sample/staleness_mean
sample/staleness_max
sample/dropped_stale_total
perf/rollout_wait_s
sample/rollout_queue_size
```

Discarded stale samples are an inherent cost of decoupling generation from optimization. Their frequency depends on the balance between generation speed and training consumption speed.

Concurrency is set by `max_concurrent_rollouts` (default 512), an upper bound only. Below it, TRL (>= 1.18) sizes the number of rollouts in flight from the vLLM server's KV-cache capacity, and starts a new group only while the queued and in-flight tokens fit in what the trainer consumes in `max(max_staleness, 1)` steps. Lower `max_concurrent_rollouts` only to protect a resource each rollout holds (tool environments, connections).

On TRL 1.17, whose fixed `max_inflight_tasks` (default `max_staleness × per_device_train_batch_size × gradient_accumulation_steps × num_processes`) this replaces, two twelve-step runs discarded 31% (2048-token completions, 16 in flight) and 46% (8192-token, 32 in flight) of scored samples as stale: long completions let generation run ahead of consumption. These numbers have not been re-measured with the token-based throttle.

If stale discards are still frequent, increase `max_staleness` rather than reducing concurrency.

## Zero-advantage groups

GRPO normalizes rewards within each group of `num_generations` samples. If every sample in a group receives the same reward, every token receives zero advantage and the group contributes no gradient.

Synchronous GRPO addresses this with `dynamic_sampling` using either `mask` or `resample`. AsyncGRPO currently rejects dynamic sampling.

On difficult datasets, the resulting wasted steps can be significant. In the twelve-step run described above, six steps had `grad_norm` equal to zero. Some of these came from groups in which every generation was incorrect, which is ordinary behavior for a 0.6B model on competition-level math problems. AsyncGRPO currently has no mechanism to recover those groups.

`completions/clipped_ratio` helps distinguish between two common causes of zero-gradient steps:

- A zero-gradient step with a high clipped ratio indicates that completions were truncated before reaching an answer.
- A zero-gradient step with a clipped ratio of zero indicates that the completions finished normally but all received the same, typically incorrect, reward.

## Checkpoints and resume

`_save_checkpoint` writes `rollout_state.json` alongside the model checkpoint. On resume, this file is used to reposition the rollout worker's dataset cursor.

Resume itself works correctly: loading `checkpoint-6` from a twelve-step run resumed at global step 6 and completed the remaining steps.

However, `prompt_index` in `rollout_state.json` is a low-water mark, not a count of completed prompts. TRL computes it as the smallest group index absent from the set of groups that have reached the model.

On TRL 1.17 this interacted poorly with stale-sample discards: the stale-discard path did not record the group of the discarded sample, so a group whose every sample was discarded never entered the completed-group set and could pin `prompt_index` indefinitely. TRL 1.18 counts dropped groups as consumed (`_trained_groups | _dropped_groups`), which should remove that pinning; this has not been re-measured here.

This occurred in two TRL 1.17 runs:

- one froze at `prompt_index = 3` while the trained-group count increased from 4 to 7;
- another froze at `prompt_index = 4` while the trained-group count increased from 6 to 11.

The consequence is duplicated work rather than lost data. Every group below the low-water mark did reach the model, but resume may regenerate and retrain groups above that mark that were already processed by the previous run.

Treat `prompt_index` as a lower bound on training progress, not as a precise progress counter.

This behavior originates upstream in TRL's `async_grpo_trainer.py` (`trl/trainer/` since TRL 1.18); it is not introduced by this repository.

After resuming, reconnect to the external vLLM server and transfer the resumed policy weights before requesting new generations.

## Attention

`AsyncGRPOTrainer` always builds the model with TRL's own tree attention (`tree_fa3`), whatever
`attn_implementation` says. Tree packing stores a prompt shared by a group's completions once and gives each
completion the prompt as its prefix, which only that attention follows: on CUDA it runs FlashAttention-3, or
FlashAttention-4 on Blackwell (sm100), from the Hub `kernels`. `attn_implementation` is therefore not used here,
and `model_init_kwargs` must not set it (TRL passes it explicitly, so setup rejects it).

Before TRL 1.17, `AsyncGRPOTrainer` loaded FlashAttention-3 only, which has no sm100 build, and this repository
replaced the model's attention with the configured `attn_implementation`. That override is gone: it also
replaced the tree attention, so completions packed under one prompt were not kept apart.

## Upstream workarounds

`dna_factory/async_grpo.py` contains an override for a value TRL hardcodes. It documents the condition under
which it can be removed.

### Response template

The rollout-worker child calls `add_response_schema` to parse completions into content, `<think>` reasoning, and `<tool_call>` blocks.

That function identifies supported chat templates using exact string equality against a fixed table. Any other template raises:

```text
ValueError("Unrecognized chat template, ...")
```

`dnotitia/Qwen3-0.6B` fails this comparison because its template wraps the assistant turn in:

```text
{% generation %}...{% endgeneration %}
```

These are the assistant-token-mask markers used by transformers. TRL's bundled `qwen3.jinja` does not contain them, even though both templates render identical text.

`apply_response_template_override` checks for this render equivalence at runtime. When the templates are equivalent, it assigns TRL's own `qwen3_template` to the tokenizer before `AsyncGRPOTrainer` pickles the tokenizer across the rollout child's spawn boundary.

TRL already skips `add_response_schema` when a response template is present, so the child no longer raises the template error.

Templates that the equivalence check does not recognize are left untouched and continue through TRL's normal error path.

This workaround can be removed once the model ships a template TRL recognizes or TRL switches from exact-string matching to structural template matching.

## Minimal launch shape

Run the generation server and training process in separate terminals with non-overlapping GPUs:

```bash
# Terminal 1: generation server
CUDA_VISIBLE_DEVICES=1 VLLM_SERVER_DEV_MODE=1 vllm serve dnotitia/Qwen3-0.6B \
  --logprobs-mode processed_logprobs \
  --weight-transfer-config '{"backend":"nccl"}' \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.9 \
  --max-model-len 16384

# Terminal 2: one-process training
CUDA_VISIBLE_DEVICES=0 python grpo.py \
  --config configs/GRPO/qwen3-0.6B-async.yaml \
  --grpo_execution async \
  --max_completion_length 8192
```