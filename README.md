# From MHA to MLA in PyTorch

This repository implements six self-attention layers from scratch in PyTorch.
The [benchmarks](benchmarks/kv_cache.py) track KV cache size and single-token decode latency as the context grows.

## Implementations

All [six layers](src/attention/attention.py) use the same scaled dot-product attention module.
They support causal and padding masks, chunked prefill, and token-by-token decoding.

| Variant | What the layer caches per token | How the heads use it |
| --- | --- | --- |
| Multi-head attention (MHA) | One key-value pair per head | Each query head uses its own pair. |
| Grouped-query attention (GQA) | One key-value pair per group | Query heads in the same group share a pair. |
| Multi-query attention (MQA) | One key-value pair | All query heads share a single pair. |
| Multi-head latent attention (MLA V1) | One compressed KV vector | Each head reconstructs its keys and values from the cached vectors. |
| MLA V2 | One compressed KV vector | Matrix absorption lets each head attend directly to the cached vectors. |
| MLA V3 | One compressed KV vector and one rotated key | Each head adds a position score using the shared key and its own rotated query. |

V1, V2, and V3 are successive implementations of MLA in this repository.
V3 applies [rotary position embeddings (RoPE)](src/attention/rope.py) in a separate branch so the content projections can still be absorbed.

## KV cache benchmark

Run the [benchmark](benchmarks/kv_cache.py) on CPU with the default settings or choose a batch size, data type, and context lengths.

```bash
uv run python benchmarks/kv_cache.py
uv run python benchmarks/kv_cache.py --batch-size 2 --dtype float16 --lengths 128 512 2048
```

The script feeds each layer the same input in causal chunks of up to 128 tokens.
This keeps the query length of each score matrix at or below 128, even as the cache grows.
At each checkpoint it sums `numel() * element_size()` over the returned cache tensors and checks the result against the expected layout.
This measures the cache retained between calls. It excludes weights, the RoPE frequency table, temporary tensors, and allocator overhead.

### Measured cache size per layer

The default run uses one FP32 sequence, 8 query heads of width 32, and 4 KV heads for GQA.
MLA uses 128 features for each latent vector. V3 adds a shared rotary key of width 32.

| Variant | Bytes/token | 512 tokens | 1,024 tokens | 2,048 tokens | 4,096 tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| MHA | 2,048 | 1 MiB | 2 MiB | 4 MiB | 8 MiB |
| GQA | 1,024 | 0.5 MiB | 1 MiB | 2 MiB | 4 MiB |
| MQA | 256 | 0.125 MiB | 0.25 MiB | 0.5 MiB | 1 MiB |
| MLA V1 / V2 | 512 | 0.25 MiB | 0.5 MiB | 1 MiB | 2 MiB |
| MLA V3 | 640 | 0.3125 MiB | 0.625 MiB | 1.25 MiB | 2.5 MiB |

- MHA, GQA, and MQA cache a key and a value per KV head. Here each KV head costs `2 * 32 * 4 = 256` bytes per token.
- MLA V1 and V2 cache the same latent vector when their weights match. Matrix absorption lets V2 skip reconstructing past keys and values. It leaves the cache size unchanged.
- MLA V3 also caches the rotated key. Its 32 FP32 values cost 128 extra bytes per token, or 0.5 MiB at 4,096 tokens.

For longer contexts, full attention still takes quadratic time. You can estimate the cache size for identical layers with `batch_size * tokens_per_sequence * layers * bytes_per_token`.

## Single-token decode latency

```bash
uv run python benchmarks/kv_cache.py --decode
uv run python benchmarks/kv_cache.py --decode --device mps
```

Each column shows how many tokens are already cached per sequence. With 4,096 tokens cached, the benchmark times token 4,097.
The timer covers one forward pass, including projections, attention, and the cache copy made by `torch.concat`.
Prefill, input preparation, and warmup happen outside the timer. Each trial reuses the same prefix and discards the updated cache.
On accelerators, the script synchronizes before and after each timed call.

### Measured latency per layer

Each cell shows **p50 / p95 in microseconds**. Lower is faster.
These results come from three runs per device on an Apple M4 Pro with PyTorch 2.15.0, FP32, batch size 1, and one PyTorch intra-op thread.
Each run used 20 warmup steps and 200 timed steps per prefix. The table reports the median of each percentile across the three runs.

| Device | Variant | 512 | 1,024 | 2,048 | 4,096 |
| --- | --- | ---: | ---: | ---: | ---: |
| CPU | MHA | 97.0 / 109.9 | 141.7 / 170.7 | 368.9 / 571.9 | 688.0 / 946.5 |
| CPU | GQA | 158.3 / 180.6 | 262.0 / 383.5 | 628.4 / 806.7 | 1468.4 / 2369.7 |
| CPU | MQA | 59.9 / 63.2 | 89.3 / 172.9 | 138.0 / 232.5 | 250.0 / 284.2 |
| CPU | MLA V1 | 186.7 / 216.8 | 345.4 / 394.9 | 591.2 / 830.2 | 1143.7 / 1459.4 |
| CPU | MLA V2 | 68.2 / 73.4 | 106.3 / 117.5 | 159.1 / 190.9 | 312.6 / 407.4 |
| CPU | MLA V3 | 104.4 / 112.3 | 144.1 / 160.0 | 202.2 / 212.4 | 382.4 / 527.3 |
| MPS | MHA | 262.5 / 686.0 | 277.9 / 434.3 | 290.3 / 554.9 | 341.1 / 381.5 |
| MPS | GQA | 286.3 / 338.4 | 302.2 / 341.0 | 406.2 / 457.8 | 668.0 / 905.6 |
| MPS | MQA | 288.3 / 352.0 | 297.4 / 329.0 | 375.2 / 509.2 | 421.2 / 480.4 |
| MPS | MLA V1 | 310.8 / 387.5 | 326.6 / 497.2 | 433.0 / 583.9 | 675.2 / 926.9 |
| MPS | MLA V2 | 305.4 / 427.0 | 358.9 / 524.1 | 427.4 / 550.5 | 789.4 / 1099.2 |
| MPS | MLA V3 | 386.2 / 420.1 | 413.7 / 552.8 | 525.7 / 667.4 | 1112.2 / 1465.1 |

At 4,096 cached tokens, median CPU latency fell from 1,143.7 µs for MLA V1 to 312.6 µs for V2.
V2 skips two projections over the full prefix. On MPS, the faster of the two varied across runs.

A separate CPU profile showed that GQA's broadcasted matrix multiplications cloned both K and V, adding about 8 MiB of temporary copies per step at this length.
These timings depend on the layer dimensions, device, and PyTorch implementation.

## Tests

The [tests](tests) compare outputs and gradients against PyTorch and check that cached decoding matches a full causal forward pass.
The [MLA tests](tests/test_multi_head_latent_attention.py) verify matrix absorption against explicit key and value projections, both with and without RoPE.

Run the suite with [uv](https://github.com/astral-sh/uv).

```bash
uv run pytest -q
```
