import pytest
import torch
from torch import nn

from attention.attention import MultiHeadAttention


@pytest.fixture
def mha_inputs():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = MultiHeadAttention(hidden_size=12, num_heads=3).eval()
        hidden = torch.randn(2, 7, 12)
        yield model, hidden


@pytest.mark.parametrize("causal", [False, True], ids=["no_mask", "causal"])
def test_mha_output_and_gradients_match_pytorch(mha_inputs, causal):
    model, hidden = mha_inputs
    reference = nn.MultiheadAttention(
        model.hidden_size, model.num_heads, batch_first=True
    ).eval()
    # PyTorch packs the three input projections in Q, K, V order.
    projections = (model.w_q, model.w_k, model.w_v)
    with torch.no_grad():
        reference.in_proj_weight.copy_(torch.cat([p.weight for p in projections]))
        reference.in_proj_bias.copy_(torch.cat([p.bias for p in projections]))
        reference.out_proj.load_state_dict(model.w_o.state_dict())

    length = hidden.size(1)
    mask = torch.ones(length, length, dtype=torch.bool).tril() if causal else None
    ref_hidden = hidden.clone().requires_grad_()
    output, _ = model(hidden.requires_grad_(), mask=mask)
    # nn.MultiheadAttention uses True for blocked positions.
    expected, _ = reference(
        ref_hidden,
        ref_hidden,
        ref_hidden,
        attn_mask=~mask if mask is not None else None,
        need_weights=False,
    )
    torch.testing.assert_close(output, expected)

    grad = torch.randn_like(output)
    output.backward(grad)
    expected.backward(grad)
    torch.testing.assert_close(hidden.grad, ref_hidden.grad)
    torch.testing.assert_close(
        torch.cat([p.weight.grad for p in projections]), reference.in_proj_weight.grad
    )
    torch.testing.assert_close(
        torch.cat([p.bias.grad for p in projections]), reference.in_proj_bias.grad
    )
    torch.testing.assert_close(model.w_o.weight.grad, reference.out_proj.weight.grad)
    torch.testing.assert_close(model.w_o.bias.grad, reference.out_proj.bias.grad)


@pytest.mark.parametrize(
    "chunks, padding",
    [
        pytest.param((4, 1, 1, 1), False, id="token_by_token"),
        pytest.param((4, 3), False, id="chunked_prefill"),
        pytest.param((2, 3, 1, 1), True, id="mixed_chunks_with_padding"),
    ],
)
@torch.inference_mode()
def test_kv_cache_matches_full_sequence(mha_inputs, chunks, padding):
    model, hidden = mha_inputs
    batch, length, _ = hidden.shape
    assert sum(chunks) == length
    causal = torch.ones(length, length, dtype=torch.bool).tril()
    if padding:
        positions = torch.arange(length)
        valid_keys = torch.stack([positions >= 2, positions < length - 1])
        causal = causal & valid_keys[:, None, None, :]

    full_output, (full_k, full_v) = model(hidden, mask=causal)
    cache = None
    start = 0
    for size in chunks:
        end = start + size
        # Use absolute query positions and only the keys available so far.
        mask = causal[..., start:end, :end] if size > 1 or padding else None
        output, cache = model(hidden[:, start:end], mask=mask, past_key_value=cache)
        torch.testing.assert_close(output, full_output[:, start:end])

        # Reordering K and V together can leave single-token outputs unchanged.
        k, v = cache
        assert k.shape == v.shape == (batch, model.num_heads, end, model.head_dim)
        torch.testing.assert_close(k, full_k[:, :, :end])
        torch.testing.assert_close(v, full_v[:, :, :end])
        start = end
