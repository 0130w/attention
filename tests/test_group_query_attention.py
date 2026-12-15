import pytest
import torch
import torch.nn.functional as F

from attention.attention import (
    GroupQueryAttention,
    MultiHeadAttention,
    MultiQueryAttention,
)

# Each case specifies the batch size, query head count, and KV head count.
LIMITS = [pytest.param(3, 8, 1, id="mqa"), pytest.param(2, 4, 4, id="mha")]
CASES = [
    pytest.param(4, 6, 2, id="distinct_axes"),
    # A misplaced batch axis can broadcast silently when B == H_kv.
    pytest.param(2, 6, 2, id="batch_equals_kv_heads"),
    pytest.param(3, 6, 3, id="two_queries_per_group"),
    pytest.param(1, 8, 2, id="single_batch"),
    *LIMITS,
]
CAUSAL_MASKS = [
    "causal",
    "shared_3d",
    "per_head_3d",
    "per_batch_4d",
    "per_head_4d",
    "shared_5d",
    "grouped_5d",
    "per_batch_head_4d",
]


@pytest.fixture
def gqa_inputs(batch, heads, kv_heads, mask_name):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        width, length = heads * 4, 7
        model = GroupQueryAttention(width, heads, kv_heads).double().eval()
        hidden = torch.randn(batch, length, width, dtype=torch.double)

        # Vary the visible context by head and the left padding by batch item.
        positions = torch.arange(length)
        distance = positions[:, None] - positions
        causal = distance >= 0
        per_head = causal & (distance <= torch.arange(heads)[:, None, None])
        per_head[0, 0] = False  # Include a fully masked query.
        valid_keys = positions >= torch.arange(batch)[:, None]
        padding = valid_keys[:, None, None, :]
        per_batch = padding & causal
        per_batch_head = padding & per_head
        masks = {
            "no_mask": None,
            "padding": padding,
            "causal": causal,
            "shared_3d": causal[None],
            "per_head_3d": per_head,
            "per_batch_4d": per_batch,
            "per_head_4d": per_head[None],
            "shared_5d": per_batch.unsqueeze(2),
            "grouped_5d": per_batch_head.unflatten(1, (kv_heads, heads // kv_heads)),
            "per_batch_head_4d": per_batch_head,
        }
        yield model, hidden, masks[mask_name]


@pytest.mark.parametrize("batch, heads, kv_heads", CASES)
@pytest.mark.parametrize("mask_name", ["no_mask", "padding", *CAUSAL_MASKS])
def test_gqa_output_and_gradients_match_pytorch(gqa_inputs):
    model, hidden, mask = gqa_inputs
    batch, length, width = hidden.shape
    output, cache = model(hidden.requires_grad_(), mask=mask)

    # PyTorch takes a flat query head axis and handles KV sharing internally.
    def project(layer, heads):
        return layer(hidden).view(batch, length, heads, model.head_dim).transpose(1, 2)

    q = project(model.w_q, model.num_heads)
    k = project(model.w_k, model.num_kv_heads)
    v = project(model.w_v, model.num_kv_heads)
    ref_mask = mask.flatten(1, 2) if mask is not None and mask.ndim == 5 else mask
    expected = F.scaled_dot_product_attention(
        q, k, v, attn_mask=ref_mask, enable_gqa=True
    )
    expected = model.w_o(expected.transpose(1, 2).reshape(batch, length, width))
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(cache, (k, v))

    inputs = (hidden, *model.parameters())
    grad = torch.randn_like(output)
    torch.testing.assert_close(
        torch.autograd.grad(output, inputs, grad),
        torch.autograd.grad(expected, inputs, grad),
    )


@pytest.mark.parametrize("batch, heads, kv_heads", CASES)
@pytest.mark.parametrize("mask_name", CAUSAL_MASKS)
@pytest.mark.parametrize(
    "chunks", [(2, 3, 1, 1), (1,) * 7], ids=["mixed", "token_by_token"]
)
@torch.inference_mode()
def test_gqa_cache_matches_full_sequence(gqa_inputs, chunks):
    model, hidden, mask = gqa_inputs
    batch, length, _ = hidden.shape
    assert sum(chunks) == length
    full_output, (full_k, full_v) = model(hidden, mask=mask)
    cache = None
    start = 0
    for size in chunks:
        end = start + size
        output, cache = model(
            hidden[:, start:end], mask=mask[..., start:end, :end], past_key_value=cache
        )
        torch.testing.assert_close(output, full_output[:, start:end])
        k, v = cache
        assert k.shape == v.shape == (batch, model.num_kv_heads, end, model.head_dim)
        torch.testing.assert_close(k, full_k[:, :, :end])
        torch.testing.assert_close(v, full_v[:, :, :end])
        start = end


@pytest.mark.parametrize("batch, heads, kv_heads", LIMITS)
@pytest.mark.parametrize(
    "mask_name",
    ["no_mask", "causal", "per_head_3d", "per_batch_4d", "per_batch_head_4d"],
)
@torch.inference_mode()
def test_gqa_matches_mqa_or_mha_with_identical_weights(gqa_inputs):
    model, hidden, mask = gqa_inputs
    reference_cls = (
        MultiQueryAttention if model.num_kv_heads == 1 else MultiHeadAttention
    )
    reference = reference_cls(model.hidden_size, model.num_heads).double().eval()
    reference.load_state_dict(model.state_dict())

    output, cache = model(hidden, mask=mask)
    expected, expected_cache = reference(hidden, mask=mask)
    if model.num_kv_heads == 1:
        # MQA omits the singleton KV head axis from its cache.
        expected_cache = tuple(t.unsqueeze(1) for t in expected_cache)
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(cache, expected_cache)
