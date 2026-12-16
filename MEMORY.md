### `target_memory` calculation:

  target_memory` = `non_block + n_layers * (attn + KV_cache + FFN)`
   n_layers - `32`
   By default, each layer has 1x `attn` and 1x `FFN`. Layer could have `attn` or `FFN`
   
   Non-block:
   `2 * vocab * hidden * dtype` - embeddings + lm head
   
   vocab - `128256`
   hidden - `4096` - vector width
   dtype - `2` - fp16
 
   KV_cache:
   `batch * (prefill_seq_len + generation_seq_len) * 2 * num_kv_heads * head_dim * kv_cache_dtype`
   
   ==batch - `96`==
   prefill_seq_len - `4096` - maximum input prompt
   generation_seq_len - `4096` - maximum output result
   2 - Key and Value
   num_kv_heads - `8` - ilość K/V headów w warstwie
   head_dim - `128` - rozmiar attention head
   kv_cache_dtype - `2` - fp16
   
   Attention_weights: (1x - `41,947,136` params)
   `((q + k + v + o) + norm) * dtype`

   q - `16,777,216` - `hidden * (num_heads * head_dim)` 
   k - `4,194,304` - `hidden * (num_kv_heads * head_dim)`
   v - `4,194,304` - `hidden * (num_kv_heads * head_dim)`
   o - `16,777,216` - `(num_kv_heads * head_dim) * hidden`
   norm - `4096`
   
   FFN_weights: (1x - `176,164,864` params)
   `3 * hidden_layer * intermediate * dtype`
   
   hidden_layer - `4096`
   intermediate - `14336` - rozmiar Feed-Forward-Network
   `3` - gate_proj + up_proj _ down_proj  (SwiGLU)
   
   LLM 128K context window not included

```yaml
mip:
  subblock_stats_args:
    - batch_size: 6
      weights_dtype: torch.bfloat16
      activations_dtype: torch.bfloat16   # required by the sweep
      kv_cache_dtype: torch.bfloat16      # required by the sweep
  human_constraints:
    target_memory: 18_197                 # the sweep overwrites this
  sweep:
    enabled: true
    memory_compression_rates: [0.80, 0.85, 0.90, 0.95]
    output_csv: ${puzzle_dir}/mip_sweep_b6.csv
```
