from math import sqrt

import torch
from torch import Tensor, nn


class Attention(nn.Module):
    """Scaled dot-product attention with broadcastable batch and head dimensions."""

    def forward(
        self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None
    ) -> Tensor:
        """Compute a weighted sum of values for each query.

        Args:
            q: Queries of shape [..., T_q, D_h].
            k: Keys of shape [..., T_kv, D_h].
            v: Values of shape [..., T_kv, D_h].
            mask: Boolean mask broadcastable to [..., T_q, T_kv].
                True allows a query to attend to a key.

        Returns:
            A tensor of shape [..., T_q, D_h]. Fully masked queries return zeros.
        """
        D = q.size(dim=-1)
        scores = q @ k.transpose(-2, -1)  # [..., T_q, T_kv]
        scores = scores / sqrt(D)
        fully_masked = None
        if mask is not None:
            fully_masked = ~mask.any(dim=-1, keepdim=True)
            scores.masked_fill_(~mask, -torch.inf)
            # Avoid NaNs from softmax over a row of -inf, then zero its weights.
            scores.masked_fill_(fully_masked, 0.0)

        weights = torch.softmax(scores, dim=-1)  # [..., T_q, T_kv]
        if fully_masked is not None:
            weights = weights.masked_fill(fully_masked, 0.0)

        output = weights @ v  # [..., T_q, D_h]
        return output


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention with a separate KV head for each query head."""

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
    """Multi-query self-attention with one KV head shared by all query heads."""

    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        assert hidden_size % num_heads == 0
        self.head_dim = hidden_size // num_heads
        # Each token produces H query vectors, one key, and one value.
        self.w_q = nn.Linear(hidden_size, hidden_size)
        self.w_k = nn.Linear(hidden_size, self.head_dim)
        self.w_v = nn.Linear(hidden_size, self.head_dim)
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


class GroupQueryAttention(nn.Module):
    """Grouped-query self-attention with one KV head per group of query heads.

    The H query heads form H_kv groups of G = H // H_kv consecutive heads.
    Query head h uses KV head h // G, with head indices starting at zero.
    """

    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int):
        super().__init__()
        assert hidden_size % num_heads == 0
        assert num_heads % num_kv_heads == 0
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.num_kv_heads = num_kv_heads
        self.kv_dim = num_kv_heads * self.head_dim
        self.num_group = num_heads // num_kv_heads  # G query heads per KV head.
        # Each token produces H query vectors and H_kv key-value pairs.
        self.w_q = nn.Linear(hidden_size, hidden_size)
        self.w_k = nn.Linear(hidden_size, self.kv_dim)
        self.w_v = nn.Linear(hidden_size, self.kv_dim)
        self.w_o = nn.Linear(hidden_size, hidden_size)
        self.attention = Attention()

    def preprocess(self, mask: Tensor | None = None) -> Tensor | None:
        """Align the mask with scores of shape [B, H_kv, G, T_q, T_kv].

        A 3D mask [H, T_q, T_kv] assigns each query head a mask shared across
        the batch. Use [B, 1, T_q, T_kv] for one mask per batch item or
        [B, H, T_q, T_kv] for one mask per item and query head. Both 2D masks
        [T_q, T_kv] and already grouped 5D masks broadcast directly.
        """
        if mask is None or mask.ndim not in (3, 4):
            return mask
        if mask.ndim == 3:  # [H, T_q, T_kv] -> [1, H, T_q, T_kv]
            mask = mask.unsqueeze(0)
        H = mask.size(dim=1)
        if H == 1:
            return mask.unsqueeze(1)  # Share the mask across both head axes.
        # Group the mask's query heads in the same order as Q.
        return mask.unflatten(1, (self.num_kv_heads, self.num_group))

    def forward(
        self,
        hidden: Tensor,
        mask: Tensor | None = None,
        past_key_value: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Attend to the current tokens and any cached tokens.

        Args:
            hidden: Current token representations of shape [B, T, hidden_size].
            mask: Boolean mask for T queries and T_past + T keys. True allows
                attention. See preprocess for supported mask shapes.
            past_key_value: Optional cached keys and values, each of shape
                [B, H_kv, T_past, D_h].

        Returns:
            output: Representations of the current tokens, [B, T, hidden_size].
            present_key_value: Updated keys and values, each of shape
                [B, H_kv, T_past + T, D_h].
        """
        B, T, D = hidden.size()
        assert D == self.hidden_size, "input shape mismatches"
        # Move T after both head axes, preserving the order of H_kv and G.
        q = (
            self.w_q(hidden)
            .reshape(B, T, self.num_kv_heads, self.num_group, self.head_dim)
            .movedim(1, 3)
        )  # [B, H_kv, G, T, D_h]
        k = (
            self.w_k(hidden)
            .reshape(B, T, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )  # [B, H_kv, T, D_h]
        v = (
            self.w_v(hidden)
            .reshape(B, T, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )  # [B, H_kv, T, D_h]
        if past_key_value is not None:
            k_cache, v_cache = past_key_value
            k = torch.concat((k_cache, k), dim=-2)
            v = torch.concat((v_cache, v), dim=-2)
        mask = self.preprocess(mask)
        # Broadcast each KV head across its G query heads to keep the cache compact.
        output = self.attention(q, k.unsqueeze(2), v.unsqueeze(2), mask)
        # Restore [B, T, H_kv, G, D_h] before merging the heads for each token.
        output = output.movedim(3, 1).contiguous().view(B, T, D)
        output = self.w_o(output)
        return (output, (k, v))
