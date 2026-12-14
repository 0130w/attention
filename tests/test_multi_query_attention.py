import pytest
import torch
import torch.nn.functional as F

from attention.attention import MultiQueryAttention


@pytest.fixture
def mqa_inputs():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        # Different batch and head counts expose incorrect KV broadcasting.
        model = MultiQueryAttention(hidden_size=12, num_heads=3).eval()
        hidden = torch.randn(2, 7, 12)
        yield model, hidden


@pytest.mark.parametrize("causal", [False, True], ids=["no_mask", "causal"])
def test_mqa_output_and_gradients_match_pytorch(mqa_inputs, causal):
    model, hidden = mqa_inputs
    batch, length, width = hidden.shape
    mask = torch.ones(length, length, dtype=torch.bool).tril() if causal else None
    output, _ = model(hidden.requires_grad_(), mask=mask)

    # PyTorch's grouped attention with one KV head is MQA.
    q = model.w_q(hidden).view(batch, length, model.num_heads, model.head_dim)
    expected = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        model.w_k(hidden).unsqueeze(1),
        model.w_v(hidden).unsqueeze(1),
        is_causal=causal,
        enable_gqa=True,
    )
    expected = model.w_o(expected.transpose(1, 2).reshape(batch, length, width))
    torch.testing.assert_close(output, expected)

    inputs = (hidden, *model.parameters())
    grad = torch.randn_like(output)
    torch.testing.assert_close(
        torch.autograd.grad(output, inputs, grad),
        torch.autograd.grad(expected, inputs, grad),
    )


@torch.inference_mode()
def test_mqa_caches_one_kv_head_across_prefill_and_decoding(mqa_inputs):
    model, hidden = mqa_inputs
    batch, length, _ = hidden.shape
    causal = torch.ones(length, length, dtype=torch.bool).tril()
    full_output, _ = model(hidden, mask=causal)

    cache = None
    start = 0
    for end in (2, 5, 6, 7):
        mask = causal[start:end, :end] if end - start > 1 else None
        output, cache = model(hidden[:, start:end], mask=mask, past_key_value=cache)
        torch.testing.assert_close(output, full_output[:, start:end])
        k, v = cache
        assert k.shape == v.shape == (batch, end, model.head_dim)
        torch.testing.assert_close(k, model.w_k(hidden[:, :end]))
        torch.testing.assert_close(v, model.w_v(hidden[:, :end]))
        start = end
