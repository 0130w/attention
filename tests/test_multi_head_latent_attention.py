from math import sqrt

import pytest
import torch
import torch.nn.functional as F
from torch.func import functional_call

from attention.attention import MultiHeadLatentAttention, MultiHeadLatentAttentionV2

pytestmark = pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64], ids=["float32", "float64"]
)

CAUSAL_MASKS = ["causal", "padding", "per_head", "batch_and_head", "fully_masked"]
ALL_MASKS = ["no_mask", *CAUSAL_MASKS]


# Vary the latent width independently of the head width to catch scaling errors.
@pytest.fixture(
    params=[
        pytest.param((2, 4, 6, 9, 8), id="wider_latent"),
        pytest.param((3, 5, 4, 11, 3), id="narrower_latent"),
        pytest.param((2, 3, 4, 7, 4), id="equal_widths"),
        pytest.param((1, 1, 8, 3, 2), id="single_head"),
    ]
)
def mla_inputs(request, dtype):
    batch, heads, head_dim, q_dim, kv_dim = request.param
    width = heads * head_dim
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        v1 = MultiHeadLatentAttention(width, heads, q_dim, kv_dim).to(dtype).eval()
        v2 = MultiHeadLatentAttentionV2(width, heads, q_dim, kv_dim).to(dtype).eval()
        hidden = torch.randn(batch, 7, width, dtype=dtype)
        yield v1, v2, hidden


@pytest.fixture
def mask(mla_inputs, mask_name):
    v1, _, hidden = mla_inputs
    batch, length, _ = hidden.shape
    positions = torch.arange(length)
    distance = positions[:, None] - positions
    causal = distance >= 0
    # Different lookback windows make the order of the heads observable.
    per_head = causal & (distance <= torch.arange(v1.num_heads)[:, None, None])
    valid_keys = (positions >= torch.arange(batch)[:, None]) & (positions < length - 1)
    padding = valid_keys[:, None, None, :]
    return {
        "no_mask": None,
        "causal": causal,
        "padding": causal & padding,
        "per_head": per_head,
        "batch_and_head": per_head & padding,
        "fully_masked": torch.zeros_like(causal),
    }[mask_name]


def assert_output_and_gradients(actual, expected, inputs):
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad),
        torch.autograd.grad(expected, inputs, grad),
    )


@pytest.mark.parametrize("mask_name", ALL_MASKS)
def test_mla_matches_pytorch_with_dense_projections(mla_inputs, mask):
    model, _, hidden = mla_inputs
    output, cache = model(hidden.requires_grad_(), mask=mask)

    # Compose each low-rank projection into a single dense matrix for the reference.
    def project(up, down):
        projected = F.linear(hidden, up.weight @ down.weight)
        heads = projected.unflatten(-1, (model.num_heads, model.head_dim))
        return heads.transpose(1, 2)

    q = project(model.w_uq, model.w_dq)
    k = project(model.w_uk, model.w_dkv)
    v = project(model.w_uv, model.w_dkv)
    expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    expected = model.w_o(expected.transpose(1, 2).flatten(2))
    assert_output_and_gradients(output, expected, (hidden, *model.parameters()))
    torch.testing.assert_close(cache, model.w_dkv(hidden))


@pytest.mark.parametrize("mask_name", ALL_MASKS)
def test_mla_v2_matches_pytorch_with_independent_weights(mla_inputs, mask):
    _, model, hidden = mla_inputs
    output, cache = model(hidden.requires_grad_(), mask=mask)

    q = F.linear(hidden, model.w_uqk.weight @ model.w_dq.weight)
    q = q.unflatten(-1, (model.num_heads, model.kv_latent_dim)).transpose(1, 2)
    latent = model.w_dkv(hidden)
    kv = latent.unsqueeze(1).expand_as(q)
    # PyTorch multiplies by scale. The original head width sets the divisor.
    expected = F.scaled_dot_product_attention(
        q, kv, kv, attn_mask=mask, scale=1 / sqrt(model.head_dim)
    )
    expected = model.w_o(expected.transpose(1, 2).flatten(2))
    assert_output_and_gradients(output, expected, (hidden, *model.parameters()))
    torch.testing.assert_close(cache, latent)


def absorbed_weights(v1):
    """Build V2's weights from V1 while keeping the gradient path to V1."""
    heads = v1.num_heads
    # nn.Linear stores [out, in]. The output projection consumes heads by column.
    uq = v1.w_uq.weight.chunk(heads, dim=0)
    uk = v1.w_uk.weight.chunk(heads, dim=0)
    uv = v1.w_uv.weight.chunk(heads, dim=0)
    out = v1.w_o.weight.chunk(heads, dim=1)
    return {
        "w_dq.weight": v1.w_dq.weight,
        "w_dkv.weight": v1.w_dkv.weight,
        "w_uqk.weight": torch.cat([k.T @ q for k, q in zip(uk, uq)], dim=0),
        "w_o.weight": torch.cat([o @ v for o, v in zip(out, uv)], dim=1),
    }


@pytest.mark.parametrize("mask_name", ALL_MASKS)
def test_absorption_preserves_output_cache_and_gradients(mla_inputs, mask):
    v1, v2, hidden = mla_inputs
    expected, expected_cache = v1(hidden.requires_grad_(), mask=mask)
    output, cache = functional_call(
        v2, absorbed_weights(v1), (hidden, mask), strict=True
    )
    assert_output_and_gradients(output, expected, (hidden, *v1.parameters()))
    torch.testing.assert_close(cache, expected_cache)


@pytest.mark.parametrize("mask_name", CAUSAL_MASKS)
@pytest.mark.parametrize(
    "chunks",
    [(4, 3), (2, 3, 1, 1), (1,) * 7],
    ids=["prefill", "mixed", "token_by_token"],
)
@pytest.mark.parametrize("version", ["v1", "v2"])
@torch.inference_mode()
def test_latent_cache_matches_full_sequence(
    mla_inputs, mask, mask_name, chunks, version
):
    v1, v2, hidden = mla_inputs
    batch, length, _ = hidden.shape
    assert sum(chunks) == length
    full_output, _ = v1(hidden, mask=mask)
    expected_cache = v1.w_dkv(hidden)
    model = v1
    if version == "v2":
        v2.load_state_dict(absorbed_weights(v1))
        model = v2

    cache = None
    start = 0
    for size in chunks:
        end = start + size
        # With a single causal query, every key in the prefix is visible.
        chunk_mask = (
            None if size == 1 and mask_name == "causal" else mask[..., start:end, :end]
        )
        output, cache = model(
            hidden[:, start:end], mask=chunk_mask, kv_latent_cache=cache
        )
        torch.testing.assert_close(output, full_output[:, start:end])
        assert cache.shape == (batch, end, model.kv_latent_dim)
        torch.testing.assert_close(cache, expected_cache[:, :end])
        start = end
