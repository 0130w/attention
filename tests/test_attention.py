import pytest
import torch
import torch.nn.functional as F

from attention.attention import Attention

CAUSAL = torch.ones(4, 4, dtype=torch.bool).tril()
VALID_KEYS = torch.tensor(
    [
        [True, True, True, False],
        [True, True, False, False],
    ]
)


@pytest.mark.parametrize("shape", [(2, 4, 8), (2, 3, 4, 8)], ids=["3d", "4d"])
@pytest.mark.parametrize(
    "mask",
    [
        pytest.param(None, id="no_mask"),
        pytest.param(CAUSAL, id="causal"),
        pytest.param(CAUSAL & VALID_KEYS[:, None, :], id="causal_right_padding"),
        pytest.param(
            CAUSAL & VALID_KEYS.flip(-1)[:, None, :], id="causal_left_padding"
        ),
    ],
)
def test_output_and_gradients_match_pytorch(shape, mask):
    rng = torch.Generator().manual_seed(42)
    q, k, v = [torch.randn(shape, generator=rng, requires_grad=True) for _ in range(3)]
    if len(shape) == 4 and mask is not None and mask.ndim == 3:
        mask = mask.unsqueeze(1)  # [B, 1, T, T] shared across heads

    output = Attention()(q, k, v, mask=mask)
    expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    torch.testing.assert_close(output, expected)

    grad_output = torch.randn(shape, generator=rng)
    grads = torch.autograd.grad(output, (q, k, v), grad_output)
    expected_grads = torch.autograd.grad(expected, (q, k, v), grad_output)
    torch.testing.assert_close(grads, expected_grads)


def test_fully_masked_query_has_zero_output_and_gradient():
    # Equal scores give the mean of visible values. The first query sees none.
    q = torch.ones(1, 3, 1, requires_grad=True)
    k = torch.ones(1, 3, 1, requires_grad=True)
    v = torch.tensor([[[1.0], [3.0], [8.0]]], requires_grad=True)
    mask = torch.ones(3, 3, dtype=torch.bool).tril()
    mask[0] = False

    output = Attention()(q, k, v, mask=mask)
    torch.testing.assert_close(output, torch.tensor([[[0.0], [2.0], [4.0]]]))

    # Isolate the masked query so other queries cannot contribute to dK or dV.
    grads = torch.autograd.grad(output[:, 0].sum(), (q, k, v))
    for grad in grads:
        torch.testing.assert_close(grad, torch.zeros_like(grad), rtol=0, atol=0)
