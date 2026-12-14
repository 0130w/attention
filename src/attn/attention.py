from math import sqrt

import torch
from torch import Tensor, nn


# Scaled Dot-Product Attention
class Attention(nn.Module):
    def forward(
        self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None
    ) -> Tensor:
        """
        Args:
            q: [B, H, T, D]
            k: [B, H, T, D]
            v: [B, H, T, D]
            mask: Boolean mask broadcastable to the attention scores.
                True allows attention. Fully masked queries return zeros.
        Returns:
            outputs: [B, H, T, D]
        """
        D = q.size(dim=-1)
        scores = q @ k.transpose(-2, -1)  # [B, H, T_q, T_k]
        scores = scores / sqrt(D)
        fully_masked = None
        if mask is not None:
            fully_masked = ~mask.any(dim=-1, keepdim=True)
            scores.masked_fill_(~mask, -torch.inf)
            scores.masked_fill_(fully_masked, 0.0)

        weights = torch.softmax(scores, dim=-1)  # [B, H, T_q, T_k]
        if fully_masked is not None:
            weights = weights.masked_fill(fully_masked, 0.0)

        output = weights @ v  # [B, H, T_q, D]
        return output


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        assert hidden_size % num_heads == 0
        self.head_dim = self.hidden_size // self.num_heads
        self.w_q = nn.Linear(hidden_size, hidden_size)
        self.w_k = nn.Linear(hidden_size, hidden_size)
        self.w_v = nn.Linear(hidden_size, hidden_size)
        self.w_o = nn.Linear(hidden_size, hidden_size)
        self.attention = Attention()

    def forward(self, hidden: Tensor, mask: Tensor | None = None) -> Tensor:
        """
        Args:
            hidden: [B, T, hidden_size]
            mask: Boolean mask broadcastable to the attention scores.
                True allows attention.
        Returns:
            output: [B, T, hidden_size]
        """
        B, T, D = hidden.shape
        if D != self.hidden_size:
            raise AssertionError
        q = (
            self.w_q(hidden)
            .reshape(B, T, self.num_heads, self.head_dim)
            .transpose(-2, -3)
        )  # [B, H, T, D_h]
        k = (
            self.w_k(hidden)
            .reshape(B, T, self.num_heads, self.head_dim)
            .transpose(-2, -3)
        )  # [B, H, T, D_h]
        v = (
            self.w_v(hidden)
            .reshape(B, T, self.num_heads, self.head_dim)
            .transpose(-2, -3)
        )  # [B, H, T, D_h]
        output = self.attention(q, k, v, mask)
        output = output.transpose(-2, -3).contiguous().view(B, T, D)
        output = self.w_o(output)
        return output


class MultiGroupAttention(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, hidden: Tensor, mask: Tensor | None) -> Tensor:
        pass
