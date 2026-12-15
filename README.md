# Attention from Scratch

I'm implementing attention mechanisms from scratch in PyTorch to understand how they work and how much memory each one needs to cache past tokens.

## Roadmap

- [x] Scaled Dot-Product Attention with causal and padding masks
- [x] Multi-Head Self-Attention (MHA) with one KV head per query head
- [x] KV caching for chunked prefill and token-by-token decoding
- [x] Multi-Query Attention (MQA) with one KV head shared by all query heads
- [x] Grouped-Query Attention (GQA) with one KV head per group of query heads
- [ ] Multi-Head Latent Attention (MLA) with a compressed KV representation
- [ ] Compare KV cache memory usage across variants as the context grows

## Tests

The tests compare outputs and gradients against PyTorch and check that cached decoding matches a full causal forward pass.

Run the suite with [uv](https://github.com/astral-sh/uv).

```bash
uv run pytest -q
```
