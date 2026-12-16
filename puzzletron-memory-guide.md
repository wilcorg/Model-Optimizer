# Puzzletron: what controls memory, and why

Model: Llama-3.1-8B-Instruct, bf16. Repository: Model-Optimizer.
All values in MiB/GiB use 2^20 / 2^30 bytes. "Estimate" means calculated from code and config, not measured.

## 0. Two different kinds of memory

Do not mix these two things:

| | A. Memory estimate of the **pruned model** | B. Real memory of the **pruning run** |
|---|---|---|
| What it is | A number that the MIP search uses as a limit | RAM/VRAM that the Puzzletron process uses |
| Example | `target_memory: 78_000` (MiB) | The 80 GB measured on Jetson Thor |
| Main parameters | `batch_size`, `prefill_seq_len`, `generation_seq_len`, dtypes, architecture | Teacher size, `micro_batch_size`, `block_size`, `eval_samples` |
| Is memory allocated? | No. It is arithmetic only. | Yes |

Changing parameters of A changes **which model you get**. It does not change the memory of the run (B).

---

## Part A. Memory estimate of the pruned model (inference)

### A1. Formula

Code: `modelopt/torch/puzzletron/subblock_stats/calc_subblock_params_and_memory.py`
(`calculate_attention_memory`, `calculate_ffn_memory`, `calculate_non_block_memory`).

```
memory_MiB = [ non_block + Σ_layers (attention + ffn) ] / 2^20

non_block_bytes  = (2·V·H + H) · w                          # embedding + lm_head + final norm
ffn_bytes(i)     = (3·H·i + H) · w                          # gate, up, down + norm
attention_bytes  = (2·H·nh·d + 2·H·Hkv·d + H) · w           # q, o, k, v + norm (weights)
                 + B · S · (2·Hkv·d) · c                    # KV cache
S = prefill_seq_len + generation_seq_len
```

A sublayer that Puzzletron sets to `no_op` (removed) costs 0.
Puzzletron always counts 2·V·H, also for models with tied embeddings.

### A2. Parameters and why they matter

| Parameter | Where | Why it changes memory |
|---|---|---|
| H `hidden_size`, I `intermediate_size`, L `num_hidden_layers`, nh, Hkv `num_key_value_heads`, d `head_dim`, V `vocab_size` | model `config.json` | They set the size of the weights and of the KV cache for each token |
| `batch_size` (B) | `mip.subblock_stats_args[0].batch_size` (must also be in `calc_subblock_stats.batch_sizes`) | KV cache grows linearly with B |
| `prefill_seq_len` | `calc_subblock_stats` | Prompt tokens. Their K and V stay in the KV cache |
| `generation_seq_len` | `calc_subblock_stats` | Output tokens. Each one adds K and V to the KV cache |
| `weights_dtype` (w), `kv_cache_dtype` (c) | `mip.subblock_stats_args` | Bytes per element: bf16 = 2, int8/fp8 = 1 |
| Attention `no_op` | chosen by MIP | Removes weights **and** the KV cache of that layer |
| FFN intermediate size | `pruning.intermediate_size_list`, chosen by MIP | Smaller FFN = fewer weights. No KV cache effect |
| Number of KV heads | GQA pruning (not in the FFN example) | Smaller KV cache and fewer k/v weights |

The KV cache stores the keys and values of all earlier tokens, so the model does not compute them again.
At the end of generation it holds prompt + output tokens. This is why S is the **sum** of the two lengths.

### A3. Llama-3.1-8B numbers

H=4096, I=14336, L=32, nh=32, Hkv=8, d=128, V=128256, bf16.

| Part | Parameters | MiB |
|---|---|---|
| Non-block | 1,050,677,248 | 2,004.01 |
| One attention layer, weights | 41,947,136 | 80.01 |
| One attention layer, KV cache | — | 0.375 · B · S / 1024 (= 32 · B at S = 8192) |
| One FFN layer, full (14336) | 176,164,864 | 336.01 |
| Whole teacher | 8,030,261,248 | 15,316.5 + 1,024 · B (at S = 8192) |

FFN memory per size: 14336 → 336.0, 11520 → 270.0, 8704 → 204.0, 5888 → 138.0, 3072 → 72.0 MiB.

KV cache for one token: 2 · 8 · 128 · 2 B = 4 KiB per layer, 128 KiB for 32 layers.

### A4. Why the example uses 78,000 MiB

- Example workload: B = 96, S = 4096 + 4096 = 8192, bf16.
- Teacher = 15,316.5 + 1,024 · 96 = **113,620.5 MiB**. The KV cache (98,304 MiB) is 87 % of it.
- 78,000 / 113,620.5 = 68.6 % ("~69 % of original", "32 % reduction").
- Probably chosen to fit one 80 GB GPU (81,559 MiB) with some free space. Not confirmed in the repo.
- `78_000` is MiB (= 76.2 GiB). The comment "78 GiB" in the config is not exact.

Check: 20 attention + 32 full FFN at B = 96 → 75,796.41 MiB. Same value as `examples/puzzletron/README.md:143`.

### A5. Batch size: effect on the result

The cost of one attention layer depends on B. The cost of one FFN layer does not.

| B (S = 8192) | Attention layer | FFN layer | MIP removes first |
|---|---|---|---|
| 1 | 112 MiB | 336 MiB | FFN size |
| 6 | 272 MiB | 336 MiB | about the same |
| 8 | 336 MiB | 336 MiB | about the same |
| 96 | 3,152 MiB | 336 MiB | attention layers |

- **B too small** (compared with production): MIP keeps attention, shrinks FFN. In production the KV cache is larger than planned → model can exceed the budget, vLLM runs fewer sequences or preempts, other engines can OOM.
- **B too large**: MIP removes many attention layers to save KV cache that you never use → accuracy loss for nothing.
- B does **not** depend on model size. It describes the deployment. B = 96 fits a datacenter server, not a Jetson.

### A6. How to select B and S

- B = maximum number of **sequences in the running batch** at the same time, for one engine replica.
  - vLLM: upper limit is `max_num_seqs`. Requests in the queue do not count. `n > 1` / beam search adds sequences.
  - Measure: Prometheus `vllm:num_requests_running` (use the peak). `vllm:num_requests_waiting` = queue, do not count.
- S = your real prompt + output lengths, not the maximum (unless you must guarantee the worst case).
- Puzzletron gives each sequence the full S. Only B · S matters for the KV cache: 96 · 8192 = 192 · 4096.
- 4096 is not a prompt length limit. It is only a planning value.

Real KV cache at runtime:
```
KV_bytes = L · (2·Hkv·d·c) · Σ_running_sequences (prompt_len + generated_len)
```
vLLM reserves a KV pool at startup and gives blocks of 16 tokens. HF static cache reserves the max length. HF dynamic cache grows.

### A7. Constraints in the MIP

Code: `modelopt/torch/puzzletron/mip/run_puzzle.py` (`PuzzleConstraints`, `to_mip_constraints`).

| Human constraint | MIP constraint |
|---|---|
| `target_memory` | `stats.memory_mib` |
| `num_params` | `stats.num_params` |
| `stats.has_attention` | `stats.has_attention` |
| `target_throughput`, `target_latency_seconds`, `target_time_to_first_token` | `stats.runtime_ms`, `stats.prefill_runtime_ms` |

- `mip_constraints` accepts any `stats.*` key (also `stats.has_ffn`, `stats.num_kv_heads`) and `[min, max]` lists.
- If `mip_constraints` is set, `human_constraints` is **ignored** (`run_puzzle.py:356-360`).
- Non-block cost is subtracted before solving and added back after it.
- Why memory and not only `num_params`: parameters do not include the KV cache. At B = 96, one attention layer saves 39× more memory per parameter than FFN. A params-only budget can give a model that does not fit the GPU.
- When weights dominate (small B, e.g. Jetson), memory and params give almost the same result.

### A8. Change B: procedure

- New B already in `calc_subblock_stats.batch_sizes`: change `subblock_stats_args[0].batch_size` and `target_memory`, run with `--mip-only`.
- New B not in the list: set `batch_sizes: [<new B>]` and `merge_with_existing_stats: true`, run step 5 again.
  If the file exists and merge is false → error. If a value is already in the file → "Failed merging".
- Always recalculate `target_memory`. For the same pruning ratio: `target ≈ ratio · teacher_memory(B)`.

### A9. Worked example: B = 6, keep 20 attention + 32 full FFN (S = 8192)

```
attn_layer = 80.01 + 6·32        = 272.01 MiB
teacher    = 2,004.01 + 32·272.01 + 32·336.01 = 21,460.51 MiB
target     = 2,004.01 + 20·272.01 + 32·336.01 = 18,196.41 MiB  (84.8 %)
num_params = 7,526,895,616     num_kv_heads = 160
```

```yaml
calc_subblock_stats:
  batch_sizes: [6]
  prefill_seq_len: 4096
  generation_seq_len: 4096
mip:
  subblock_stats_args:
    - batch_size: 6
      weights_dtype: torch.bfloat16
      activations_dtype: torch.bfloat16
      kv_cache_dtype: torch.bfloat16
  mip_constraints:
    stats.memory_mib: 18_197
    stats.has_attention: [20, 20]
    stats.has_ffn: [32, 32]
```

Count constraints are necessary: at B = 6 attention and FFN cost almost the same, so a memory budget alone can give another shape.
The default `num_params: 7_000_000_000` would make this shape impossible (7.53 B > 7 B). `mip_constraints` avoids it.
Check in `log.txt` → `Total costs`. Exact per-sublayer values: `subblock_stats.json` in `puzzle_dir`.

Script:
```python
import json
c = json.load(open("config.json"))
H, I, L = c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"]
nh, kvh, V = c["num_attention_heads"], c["num_key_value_heads"], c["vocab_size"]
d = c.get("head_dim") or H // nh
B, S, w, kv = 6, 4096 + 4096, 2, 2
MiB = 2**20
non_block = (2 * V * H + H) * w / MiB
attn = ((2 * H * nh * d + 2 * H * kvh * d + H) * w + B * S * 2 * kvh * d * kv) / MiB
ffn = lambda i: (3 * H * i + H) * w / MiB
print(non_block + L * (attn + ffn(I)), non_block + 20 * attn + 32 * ffn(I))
```

---

## Part B. Real memory of the pruning run

### B1. Parameters and why they matter

| Parameter | Where | Why it changes memory |
|---|---|---|
| Teacher size and dtype | model | Weights stay on GPU in steps 3, 6, 7 (Llama 8B bf16 = 14.96 GiB) |
| `pruning.micro_batch_size` (default **4**) | `pruning/pruning_defaults.yaml:12` | Tokens per forward pass in step 3 |
| `scoring.micro_batch_size` (1), `realize_model.micro_batch_size` (1) | `Llama-3_1-8B.yaml:45,98` | Tokens per forward pass in steps 6, 7 |
| `block_size` (8192) | `validate_model_defaults.yaml:3` (used by steps 3, 6, 7) | Tokens per sample. Logits, activations, hidden states grow linearly |
| `scoring.eval_samples` (8), `realize_model.eval_samples` (128) | `Llama-3_1-8B.yaml:44,97` | Teacher hidden states kept on CPU: 64 MiB per sample at 8192 |
| `pruning.eval_samples` (1000) | `pruning_defaults.yaml` | Run time, not peak memory |
| Vocabulary size V | model | Logits = tokens × V. 128,256 is large |
| Attention kernel | Transformers default (SDPA) | Flash / mem-efficient: linear. "Math" kernel: quadratic in `block_size` |
| `--nproc_per_node` | torchrun | Steps 3, 6, 7 split layers across GPUs. Jetson has one GPU → use 1 |
| PyTorch caching allocator | runtime | Keeps freed memory reserved. Use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| Jetson unified memory | hardware | CPU and GPU share 128 GB. Count RAM + VRAM together |
| Dataset | `load_from_disk` | Memory-mapped Arrow. Small process RAM, uses page cache |

Not relevant for the run: `batch_size` (B), `target_memory`, `prefill_seq_len`, `generation_seq_len`.
Runtime benchmark (which would allocate batch B) is off: `runtime_stats` has no `enabled` key.

### B2. Large items (calculated)

| Item | Size at block 8192 | Size at block 4096 |
|---|---|---|
| Teacher weights, bf16 | 14.96 GiB | 14.96 GiB |
| Logits, one sequence, bf16 (fp32 = 2×) | 1.96 GiB | 0.98 GiB |
| Step 3 logits, mbs 4 | 7.83 GiB | 3.91 GiB |
| Step 6/7 logits, teacher + student, mbs 1 | 3.91 GiB | 1.96 GiB |
| Step 6 teacher hidden states, CPU (8 samples) | 0.5 GiB | 0.25 GiB |
| Step 7 teacher hidden states, CPU (128 samples) | 8 GiB | 4 GiB |
| CPU copy of `lm_head` | 0.98 GiB | 0.98 GiB |

### B3. Rough peak for each step (estimate, single GPU)

| Step | VRAM | Host RAM | Cause |
|---|---|---|---|
| 2. Convert HF → AnyModel | ≈ 0 | 15–30 GiB | Teacher on CPU, save |
| 3. Activation scoring | 25–40 GiB | 2–5 GiB | Weights + mbs 4 × 8192 logits + temporaries |
| 4. Prune and save checkpoints | ≈ 0 | 15–30 GiB | Teacher state dict + pruned copy |
| 5. Library and statistics | ≈ 0 | < 2 GiB | Arithmetic on meta device |
| 6. One-block scores | 20–30 GiB | 2–4 GiB | Weights + teacher/student logits |
| 7. MIP, realize, validate | 20–30 GiB | 10–15 GiB | Hidden states on CPU + student |

Measured on Jetson Thor: about 80 GB. This is more than the estimate. Possible causes: allocator cache, page cache, CPU + GPU weight copies during loading, uncounted temporaries.

| Configuration | Step 3 GPU | Step 7 host RAM |
|---|---|---|
| mbs 4, block 8192 (default) | 25–40 GiB | 10–15 GiB |
| mbs 4, block 4096 | 20–28 GiB | 6–11 GiB |
| mbs 1, block 8192 | 18–24 GiB | 10–15 GiB |
| mbs 1, block 4096 | 17–20 GiB | 6–11 GiB |

Floor: about 16–17 GiB GPU (weights + overhead).

### B4. How to decrease (best first)

1. `pruning.micro_batch_size: 1` — no effect on score quality.
2. `--nproc_per_node 1` on Jetson.
3. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
4. `realize_model.eval_samples: 128 → 32` — step 7 CPU hidden states 8 → 2 GiB.
5. `block_size: 8192 → 4096` — halves all token-dependent items. Shorter context in scores. Double `eval_samples` to keep the same token count (more time, more CPU memory in step 7).
6. `realize_model.skip_validation: true` — no accuracy numbers.

### B5. How to measure

Run a monitor and compare timestamps with the `Puzzletron Progress N/8` lines in `log.txt`.
- Jetson: `tegrastats --interval 1000 --logfile mem.log`
- Discrete GPU: `nvidia-smi --query-gpu=timestamp,memory.used --format=csv -l 1` and `free -m -s 1`

---

## Part C. Not analyzed yet

- Memory of distillation (Megatron-Bridge, `examples/megatron_bridge/distill.py`). It is full training: student weights, gradients, optimizer states, plus teacher. It needs much more memory than pruning.

## Known issues found

- `examples/puzzletron/README.md:143` shows `stats.num_params` = 7.53 B, but the config has `num_params: 7_000_000_000`. The output was probably made without that constraint.
- Config comment "78 GiB" is not exact: the value is MiB.

## Glossary

| Term | Meaning |
|---|---|
| KV cache | Stored keys and values of earlier tokens, one set per attention layer |
| Prefill | First forward pass over the whole prompt |
| Generation / decode | Making output tokens one at a time |
| GQA | Grouped-query attention: fewer K/V heads (Hkv) than query heads (nh) |
| FFN / MLP | Feed-forward sublayer (gate, up, down projections) |
| `no_op` | Sublayer removed by Puzzletron |
| MIP | Mixed-integer program. Selects one variant per sublayer to maximize accuracy under constraints |
| Teacher / student | Original model / pruned model |
| bf16 | 16-bit float, 2 bytes |
| MiB vs MB | MiB = 2^20 bytes, MB = 10^6 bytes |
| `micro_batch_size` | Sequences in one forward pass during pruning/scoring |
| `block_size` | Token length of each data sample during pruning/scoring |
