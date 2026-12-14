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
            q: [B, H, T_q, D]
            k: [B, H, T_kv, D] or [B, 1, T_kv, D] for shared keys.
            v: [B, H, T_kv, D] or [B, 1, T_kv, D] for shared values.
            mask: Boolean mask broadcastable to the attention scores.
                True allows attention. Fully masked queries return zeros.
        Returns:
            outputs: [B, H, T_q, D]
        """
        D = q.size(dim=-1)
        scores = q @ k.transpose(-2, -1)  # [B, H, T_q, T_kv]
        scores = scores / sqrt(D)
        fully_masked = None
        if mask is not None:
            fully_masked = ~mask.any(dim=-1, keepdim=True)
            scores.masked_fill_(~mask, -torch.inf)
            scores.masked_fill_(fully_masked, 0.0)

        weights = torch.softmax(scores, dim=-1)  # [B, H, T_q, T_kv]
        if fully_masked is not None:
            weights = weights.masked_fill(fully_masked, 0.0)

        output = weights @ v  # [B, H, T_q, D]
        return output


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
    ):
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

    def forward(
        self,
        hidden: Tensor,
        mask: Tensor | None = None,
        past_key_value: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """
        Args:
            hidden: [B, T, hidden_size]
            mask: Boolean mask broadcastable to the attention scores.
                True allows attention.
            past_key_value: Optional tuple of cached keys and values, each of
                shape [B, H, T_past, D_h].
        Returns:
            output: [B, T, hidden_size]
            present_key_value: Updated keys and values, each of shape
                [B, H, T_past + T, D_h].
        """
        B, T, D = hidden.shape
        assert D == self.hidden_size, "input shape mismatches"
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
        if past_key_value is not None:
            k_cache, v_cache = past_key_value
            k = torch.concat((k_cache, k), dim=-2)
            v = torch.concat((v_cache, v), dim=-2)
        output = self.attention(q, k, v, mask)
        output = output.transpose(-2, -3).contiguous().view(B, T, D)
        output = self.w_o(output)
        return (output, (k, v))


class MultiQueryAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads  # only for query head
        assert hidden_size % num_heads == 0
        self.head_dim = hidden_size // num_heads
        self.w_q = nn.Linear(
            hidden_size, hidden_size
        )  # w_q: [B, T, D] -> [B, T, D], then reshape to [B, H, T, D_h]
        self.w_k = nn.Linear(
            hidden_size, self.head_dim
        )  # w_k: [B, T, D] -> [B, T, D_h]
        self.w_v = nn.Linear(
            hidden_size, self.head_dim
        )  # w_v: [B, T, D] -> [B, T, D_h]
        self.w_o = nn.Linear(hidden_size, hidden_size)  # w_o: [B, T, D] -> [B, T, D]
        self.attention = Attention()

    def forward(
        self,
        hidden: Tensor,
        mask: Tensor | None = None,
        past_key_value: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """
        Args:
            hidden: [B, T, hidden_size]
            mask: Boolean mask broadcastable to the attention scores.
                True allows attention.
            past_key_value: Optional tuple of cached keys and values shared
                across all query heads, each of shape [B, T_past, D_h].
        Returns:
            output: [B, T, hidden_size]
            present_key_value: Updated keys and values, each of shape
                [B, T_past + T, D_h].
        """
        B, T, D = hidden.size()
        assert D == self.hidden_size, "input shape mismatches"
        q = (
            self.w_q(hidden)
            .reshape(B, T, self.num_heads, self.head_dim)
            .transpose(-2, -3)
        )  # [B, H, T, D_h]
        k = self.w_k(hidden)  # [B, T, D_h]
        v = self.w_v(hidden)  # [B, T, D_h]
        if past_key_value is not None:
            k_cache, v_cache = past_key_value
            k = torch.concat((k_cache, k), dim=-2)
            v = torch.concat((v_cache, v), dim=-2)
        output = self.attention(
            q, k.unsqueeze(1), v.unsqueeze(1), mask
        )  # [B, H, T, D_h]
        output = output.transpose(-2, -3).contiguous().view(B, T, D)
        output = self.w_o(output)
        return (output, (k, v))
