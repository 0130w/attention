import pytest
import torch

from attention.rope import RotaryEmbedding


def rotate_pairs(x, positions, base):
    """Reference rotation using only real arithmetic on even and odd channels."""
    width = x.size(-1)
    frequencies = torch.tensor(
        [base ** (-2 * i / width) for i in range(width // 2)], dtype=torch.float64
    )
    angles = positions[:, None] * frequencies
    cos, sin = angles.cos(), angles.sin()
    even, odd = x[..., ::2], x[..., 1::2]
    pairs = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return pairs.flatten(-2).to(x.dtype)


@pytest.mark.parametrize("width, base", [(2, 10000.0), (8, 10000.0), (12, 64.0)])
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64], ids=["float32", "float64"]
)
def test_rope_matches_real_rotation_and_gradients(width, base, dtype):
    rng = torch.Generator().manual_seed(42)
    rope = RotaryEmbedding(width, max_seq_len=16, base=base)
    # Exercise the transposed layout produced when splitting attention heads.
    x = torch.randn(2, 5, 3, width, generator=rng, dtype=dtype).transpose(1, 2)
    x.requires_grad_()
    positions = torch.tensor([7, 0, 3, 7, 15])
    output = rope(x, positions)
    expected = rotate_pairs(x, positions, base)
    # The cached angles are computed in float32 even for float64 inputs.
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=2e-6)

    grad = torch.randn(output.shape, generator=rng, dtype=dtype)
    torch.testing.assert_close(
        torch.autograd.grad(output, x, grad),
        torch.autograd.grad(expected, x, grad),
        rtol=1e-5,
        atol=2e-6,
    )


def test_zero_position_and_norm_preservation():
    rope = RotaryEmbedding(8, max_seq_len=7)
    x = torch.randn(2, 3, 7, 8, generator=torch.Generator().manual_seed(42))
    output = rope(x, torch.arange(7))
    torch.testing.assert_close(output[:, :, 0], x[:, :, 0])
    torch.testing.assert_close(output.norm(dim=-1), x.norm(dim=-1))


def test_shifting_queries_and_keys_together_preserves_scores():
    rng = torch.Generator().manual_seed(42)
    rope = RotaryEmbedding(8, max_seq_len=128)
    q = torch.randn(2, 3, 2, 8, generator=rng)
    k = torch.randn(2, 3, 7, 8, generator=rng)

    def scores(offset):
        queries = rope(q, torch.arange(5, 7) + offset)
        keys = rope(k, torch.arange(7) + offset)
        return queries @ keys.transpose(-1, -2)

    torch.testing.assert_close(scores(0), scores(100))


def test_chunked_rotation_matches_full_sequence():
    rope = RotaryEmbedding(8, max_seq_len=128)
    x = torch.randn(2, 3, 7, 8, generator=torch.Generator().manual_seed(42))
    positions = torch.arange(121, 128)
    # New keys keep their absolute positions when appended to the KV cache.
    chunks = (slice(0, 4), slice(4, 6), slice(6, 7))
    keys = [rope(x[:, :, chunk], positions[chunk]) for chunk in chunks]
    torch.testing.assert_close(torch.cat(keys, dim=-2), rope(x, positions))


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16], ids=["float16", "bfloat16"]
)
def test_low_precision_inputs_preserve_dtype(dtype):
    rope = RotaryEmbedding(8, max_seq_len=4096)
    x = torch.randn(2, 3, 4, 8, generator=torch.Generator().manual_seed(42)).to(dtype)
    positions = torch.arange(2047, 2051)
    torch.testing.assert_close(rope(x, positions), rope(x.float(), positions).to(dtype))


def test_rotation_table_is_complex_and_nonpersistent():
    rope = RotaryEmbedding(4, max_seq_len=8)
    assert rope.freq_cis.shape == (8, 2)
    assert rope.freq_cis.is_complex()
    torch.testing.assert_close(rope.freq_cis.abs(), torch.ones(8, 2))
    assert not rope.state_dict()


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float16, torch.bfloat16],
    ids=["float32", "float16", "bfloat16"],
)
def test_module_cast_preserves_both_rotation_components(dtype):
    rope = RotaryEmbedding(4, max_seq_len=8).to(dtype=dtype)
    x = torch.tensor([[[[1.0, 0.0, 0.0, 1.0]]]], dtype=dtype)
    positions = torch.tensor([1])
    expected = rotate_pairs(x, positions, rope.base)
    torch.testing.assert_close(rope(x, positions), expected)


def test_strided_channels_match_contiguous_inputs():
    rope = RotaryEmbedding(8, max_seq_len=4)
    positions = torch.arange(4)
    x = torch.randn(2, 3, 4, 16, generator=torch.Generator().manual_seed(42))
    # Cover nonadjacent pairs, an odd storage offset, and an odd row stride.
    for view in (x[..., ::2], x[..., 1:9], x[..., :9].contiguous()[..., :8]):
        torch.testing.assert_close(
            rope(view, positions), rope(view.contiguous(), positions)
        )
