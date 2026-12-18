"""Measure one attention layer's KV cache size or single-token decode latency."""

import argparse
from collections.abc import Iterator
from math import ceil
from statistics import median
from time import perf_counter_ns

import torch
from torch import Tensor, nn

from attention.attention import (
    GroupQueryAttention,
    MultiHeadAttention,
    MultiHeadLatentAttention,
    MultiHeadLatentAttentionV2,
    MultiHeadLatentAttentionV3,
    MultiQueryAttention,
)

NUM_HEADS = 8
HEAD_DIM = 32
HIDDEN_SIZE = NUM_HEADS * HEAD_DIM
NUM_KV_HEADS = 4
Q_LATENT_DIM = 128
KV_LATENT_DIM = 128
ROPE_DIM = 32
CHUNK_SIZE = 128

type Cache = Tensor | tuple[Tensor, Tensor]


def variants(max_seq_len: int):
    """Yield a layer and its expected number of cached elements per token."""
    dims = (HIDDEN_SIZE, NUM_HEADS)
    mla_dims = (*dims, Q_LATENT_DIM, KV_LATENT_DIM)
    yield "MHA", MultiHeadAttention(*dims), 2 * NUM_HEADS * HEAD_DIM
    yield "GQA", GroupQueryAttention(*dims, NUM_KV_HEADS), 2 * NUM_KV_HEADS * HEAD_DIM
    yield "MQA", MultiQueryAttention(*dims), 2 * HEAD_DIM
    yield "MLA V1", MultiHeadLatentAttention(*mla_dims), KV_LATENT_DIM
    yield "MLA V2", MultiHeadLatentAttentionV2(*mla_dims), KV_LATENT_DIM
    v3 = MultiHeadLatentAttentionV3(*mla_dims, ROPE_DIM, max_seq_len)
    yield "MLA V3", v3, KV_LATENT_DIM + ROPE_DIM


def cache_bytes(cache: Cache) -> int:
    """Count both K and V for conventional attention, or the single MLA cache."""
    tensors = cache if isinstance(cache, tuple) else (cache,)
    return sum(t.numel() * t.element_size() for t in tensors)


def prefill(
    model: nn.Module, hidden: Tensor, lengths: list[int]
) -> Iterator[tuple[int, Cache]]:
    """Grow a single cache and yield it at each requested prefix length."""
    cache = None
    start = 0
    for length in lengths:
        while start < length:
            end = min(start + CHUNK_SIZE, length)
            # Each new query sees the prefix plus its own causal part of the chunk.
            mask = torch.ones(
                end - start, end, dtype=torch.bool, device=hidden.device
            ).tril(diagonal=start)
            _, cache = model(hidden[:, start:end], mask, cache)
            start = end
        assert cache is not None
        yield length, cache


def decode_latency(
    model: nn.Module, token: Tensor, cache: Cache, warmup: int, repeats: int
) -> tuple[float, float]:
    """Return the median and nearest-rank p95 wall time in microseconds per step."""
    sync = None
    if token.device.type == "mps":
        sync = torch.mps.synchronize
    elif token.device.type == "cuda":
        sync = torch.cuda.synchronize

    # One unpadded query can attend to the whole prefix and itself. Each call
    # returns a new cache, which we discard to keep the prefix length fixed.
    for _ in range(warmup):
        model(token, None, cache)

    samples = []
    for _ in range(repeats):
        if sync is not None:
            sync()  # Drain earlier work before starting the clock.
        start = perf_counter_ns()
        model(token, None, cache)
        if sync is not None:
            sync()  # Include device execution in this step's latency.
        samples.append((perf_counter_ns() - start) / 1_000)
    samples.sort()
    return median(samples), samples[ceil(0.95 * repeats) - 1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=[512, 1024, 2048, 4096],
        help="Context lengths in tokens per sequence",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Sequences per batch")
    parser.add_argument(
        "--dtype",
        choices=["float32", "float16", "bfloat16"],
        default="float32",
        help="Layer and cache data type",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "mps", "cuda"],
        default="cpu",
        help="Device for the attention layer",
    )
    parser.add_argument(
        "--decode",
        action="store_true",
        help="Time one new token per sequence after each cached prefix",
    )
    parser.add_argument(
        "--warmup", type=int, default=20, help="Untimed decode steps per prefix"
    )
    parser.add_argument(
        "--repeats", type=int, default=200, help="Timed decode steps per prefix"
    )
    parser.add_argument(
        "--threads", type=int, default=1, help="PyTorch intra-op threads"
    )
    args = parser.parse_args()
    args.lengths = sorted(set(args.lengths))
    if args.batch_size < 1 or args.lengths[0] < 1:
        parser.error("Batch size and context lengths must be positive.")
    if args.warmup < 0 or args.repeats < 1 or args.threads < 1:
        parser.error(
            "Warmup must be nonnegative. Repeats and threads must be positive."
        )
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    return args


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    lengths = args.lengths
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    # Reserve the next token and its RoPE position after the longest prefix.
    max_seq_len = lengths[-1] + int(args.decode)
    hidden = torch.randn(
        args.batch_size, max_seq_len, HIDDEN_SIZE, dtype=getattr(torch, args.dtype)
    ).to(args.device)
    print(
        f"PyTorch {torch.__version__} | {args.device} | {args.dtype} | "
        f"batch={args.batch_size} | threads={args.threads}"
    )
    if args.decode:
        print(
            f"Single-token decode per layer (p50 / p95 in us) | "
            f"warmup={args.warmup} | repeats={args.repeats}"
        )
        print(f"{'Variant':<8}", *(f"{n:>9} cached" for n in lengths))
    else:
        print("KV cache per layer (MiB) at each context length in tokens")
        print(f"{'Variant':<8} {'Bytes/token':>11}", *(f"{n:>10}" for n in lengths))

    for name, model, elements in variants(max_seq_len):
        model.eval().to(hidden)
        per_token = elements * hidden.element_size()
        row = [f"{name:<8}"]
        if not args.decode:
            row.append(f"{per_token:>11}")
        for length, cache in prefill(model, hidden, lengths):
            size = cache_bytes(cache)
            expected = args.batch_size * length * per_token
            if size != expected:
                raise AssertionError(
                    f"{name} at {length} tokens: {size} != {expected} bytes"
                )
            if args.decode:
                token = hidden[:, length : length + 1]
                p50, p95 = decode_latency(
                    model, token, cache, args.warmup, args.repeats
                )
                row.append(f"{p50:>7.1f} / {p95:>6.1f}")
            else:
                row.append(f"{size / 2**20:>10.5g}")
        print(*row, flush=True)


if __name__ == "__main__":
    main()
