"""Self-attention variants with different KV cache layouts.

In tensor shapes, B is the batch size, H is the number of query heads, and
D_h is the width of one head. With T new tokens and T_past cached tokens,
each head attends from T_q = T queries to T_kv = T_past + T keys.

Callers supply the mask. For causal attention, query i in the current chunk
can attend to keys 0 through T_past + i, inclusive.
"""

from math import sqrt

import torch
from torch import Tensor, nn

from attention.rope import RotaryEmbedding


class Attention(nn.Module):
    """Scaled dot-product attention with broadcastable batch and head dimensions."""

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        mask: Tensor | None = None,
        scale: float | None = None,
    ) -> Tensor:
        """Compute a weighted sum of values for each query.

        Args:
            q: Queries of shape [..., T_q, D_h].
            k: Keys of shape [..., T_kv, D_h].
            v: Values of shape [..., T_kv, D_v]. D_v can differ from D_h.
            mask: Boolean mask broadcastable to [..., T_q, T_kv].
                True allows a query to attend to a key.
            scale: Divisor for the query-key dot products before softmax.
                Defaults to sqrt(q.size(-1)).

        Returns:
            A tensor of shape [..., T_q, D_v]. Fully masked queries return zeros.
        """
        D = q.size(dim=-1)
        scores = q @ k.transpose(-2, -1)  # [..., T_q, T_kv]
        if scale is None:
            scores = scores / sqrt(D)
        else:
            scores = scores / scale
        fully_masked = None
        if mask is not None:
            fully_masked = ~mask.any(dim=-1, keepdim=True)
            scores.masked_fill_(~mask, -torch.inf)
            # Softmax would produce NaNs for a row containing only -inf.
            scores.masked_fill_(fully_masked, 0.0)

        weights = torch.softmax(scores, dim=-1)  # [..., T_q, T_kv]
        if fully_masked is not None:
            # A row of zero scores gives uniform weights. Discard them here.
            weights = weights.masked_fill(fully_masked, 0.0)

        output = weights @ v  # [..., T_q, D_v]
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
        """Attend to the current tokens and any cached tokens.

        Args:
            hidden: Current token representations of shape [B, T, hidden_size].
            mask: Boolean mask broadcastable to [B, H, T, T_kv].
                True allows a query to attend to a key.
            past_key_value: Cached keys and values, each of shape [B, H, T_past, D_h].

        Returns:
            output: Representations of the current tokens, [B, T, hidden_size].
            present_key_value: Updated keys and values, each of shape [B, H, T_kv, D_h].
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
            # Keep keys and values in token order so mask columns stay aligned.
            k_cache, v_cache = past_key_value
            k = torch.concat((k_cache, k), dim=-2)
            v = torch.concat((v_cache, v), dim=-2)
        output = self.attention(q, k, v, mask)
        # Bring the heads for each token together before merging H and D_h.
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
        """Attend to a single sequence of keys and values shared by all heads.

        Args:
            hidden: Current token representations of shape [B, T, hidden_size].
            mask: Boolean mask broadcastable to [B, H, T, T_kv].
                True allows a query to attend to a key.
            past_key_value: Cached keys and values, each of shape [B, T_past, D_h].

        Returns:
            output: Representations of the current tokens, [B, T, hidden_size].
            present_key_value: Updated keys and values, each of shape [B, T_kv, D_h].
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
        # Add a singleton head axis for broadcasting. The cache stays three-dimensional.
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

        A 3D mask [H, T_q, T_kv] specifies one mask per query head across the
        batch. Use [B, 1, T_q, T_kv] for one mask per batch item or
        [B, H, T_q, T_kv] for one mask per item and query head. Shared 2D masks
        [T_q, T_kv] and grouped 5D masks already broadcast to the score shape.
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
            mask: Boolean mask for T queries and T_kv keys. True allows a query
                to attend to a key. See preprocess for supported mask shapes.
            past_key_value: Cached keys and values, each of shape
                [B, H_kv, T_past, D_h].

        Returns:
            output: Representations of the current tokens, [B, T, hidden_size].
            present_key_value: Updated keys and values, each of shape
                [B, H_kv, T_kv, D_h].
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


class MultiHeadLatentAttention(nn.Module):
    """Multi-head latent attention with one cached KV vector per token.

    Queries use a separate latent representation that is local to each call.
    All heads share the cached KV representation. Each head projects it into
    its own keys and values before computing attention.

    Args:
        hidden_size: Input and output width. Must be divisible by num_heads.
        num_heads: Number of attention heads.
        q_latent_dim: Width of the intermediate query representation.
        kv_latent_dim: Number of elements cached per token in this layer.
    """

    def __init__(
        self, hidden_size: int, num_heads: int, q_latent_dim: int, kv_latent_dim: int
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        assert hidden_size % num_heads == 0
        self.head_dim = hidden_size // num_heads
        self.q_latent_dim = q_latent_dim
        self.kv_latent_dim = kv_latent_dim

        # Factor the query projection through a vector of width q_latent_dim.
        self.w_dq = nn.Linear(hidden_size, q_latent_dim, bias=False)
        self.w_uq = nn.Linear(q_latent_dim, hidden_size, bias=False)

        # Keys and values share a down-projection but have separate up-projections.
        self.w_dkv = nn.Linear(hidden_size, kv_latent_dim, bias=False)
        self.w_uk = nn.Linear(kv_latent_dim, hidden_size, bias=False)
        self.w_uv = nn.Linear(kv_latent_dim, hidden_size, bias=False)
        self.attention = Attention()
        self.w_o = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        hidden: Tensor,
        mask: Tensor | None = None,
        kv_latent_cache: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute attention for the current tokens and update the latent cache.

        Args:
            hidden: Current token representations of shape [B, T, hidden_size].
            mask: Boolean mask broadcastable to [B, H, T, T_kv].
                True allows a query to attend to a key.
            kv_latent_cache: Latent vectors for past tokens, [B, T_past, kv_latent_dim].

        Returns:
            output: Representations of the current tokens, [B, T, hidden_size].
            kv_latent: Updated cache of shape [B, T_past + T, kv_latent_dim].
        """
        B, T, D = hidden.shape
        assert D == self.hidden_size, "input shape mismatches"

        # Only the current tokens need queries. Split the up-projection into H heads.
        q = (
            self.w_uq(self.w_dq(hidden))
            .unflatten(2, (self.num_heads, self.head_dim))
            .movedim(2, 1)
        )  # [B, H, T, D_h]

        # Append one latent vector per new token along the sequence axis.
        kv_latent = self.w_dkv(hidden)  # [B, T, kv_latent_dim]
        if kv_latent_cache is not None:
            kv_latent = torch.concat((kv_latent_cache, kv_latent), dim=1)

        # This version reconstructs K and V for all T_kv tokens on every call.
        k = (
            self.w_uk(kv_latent)
            .unflatten(2, (self.num_heads, self.head_dim))
            .movedim(2, 1)
        )  # [B, H, T_kv, D_h]
        v = (
            self.w_uv(kv_latent)
            .unflatten(2, (self.num_heads, self.head_dim))
            .movedim(2, 1)
        )  # [B, H, T_kv, D_h]

        # Merge the heads for each new token. The output length stays T.
        output = (
            self.attention(q, k, v, mask).movedim(1, 2).contiguous().view(B, T, D)
        )  # [B, T, D]
        output = self.w_o(output)
        return (output, kv_latent)


class MultiHeadLatentAttentionV2(nn.Module):
    """Multi-head latent attention with absorbed key and value projections.

    Each head attends directly to the shared KV latent vectors of width D_c
    (kv_latent_dim). This avoids reconstructing keys and values for the
    entire prefix at each decoding step.

    To match MultiHeadLatentAttention, copy its two down-projections and
    combine its weights per head. In PyTorch's [out, in] weight layout,
    take the rows of W_uq, W_uk, and W_uv and the columns of W_o for that head.
    Stack the W_uk.T @ W_uq blocks vertically to form w_uqk.weight and the
    W_o @ W_uv blocks horizontally to form w_o.weight.

    Args:
        hidden_size: Input and output width. Must be divisible by num_heads.
        num_heads: Number of query heads.
        q_latent_dim: Width of the query representation shared by all heads.
        kv_latent_dim: Width of the single KV vector cached per token.
    """

    def __init__(
        self, hidden_size: int, num_heads: int, q_latent_dim: int, kv_latent_dim: int
    ):
        super().__init__()
        assert hidden_size % num_heads == 0
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_latent_dim = q_latent_dim
        self.kv_latent_dim = kv_latent_dim
        self.w_dkv = nn.Linear(hidden_size, kv_latent_dim, bias=False)
        self.w_dq = nn.Linear(hidden_size, q_latent_dim, bias=False)
        # Absorb each head's key projection into its query projection.
        self.w_uqk = nn.Linear(q_latent_dim, num_heads * kv_latent_dim, bias=False)
        # Combine the heads' weighted latent vectors in one output projection.
        self.w_o = nn.Linear(num_heads * kv_latent_dim, hidden_size, bias=False)
        self.attention = Attention()

    def forward(
        self,
        hidden: Tensor,
        mask: Tensor | None = None,
        kv_latent_cache: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Attend in the KV latent space and append the current tokens to the cache.

        Args:
            hidden: Current token representations of shape [B, T, hidden_size].
            mask: Boolean mask broadcastable to [B, H, T, T_kv].
                True allows a query to attend to a key.
            kv_latent_cache: Cached latent vectors of shape [B, T_past, D_c].

        Returns:
            output: Representations of the current tokens, [B, T, hidden_size].
            kv_latent: Updated cache of shape [B, T_past + T, D_c].
        """
        B, T, D = hidden.shape
        assert D == self.hidden_size, "input shape mismatches"
        # Project each token's shared query into H vectors of width D_c.
        q = (
            self.w_uqk(self.w_dq(hidden))
            .reshape(B, T, self.num_heads, self.kv_latent_dim)
            .movedim(2, 1)
        )  # [B, H, T, D_c]

        # Keep the cache three-dimensional and append along the sequence axis.
        kv_latent = self.w_dkv(hidden)  # [B, T, D_c]
        if kv_latent_cache is not None:
            kv_latent = torch.concat((kv_latent_cache, kv_latent), dim=1)

        # Broadcast the same latent vectors across heads as both keys and values.
        # Absorption preserves the dot products, so we still divide by sqrt(D_h).
        output = self.attention(
            q, kv_latent.unsqueeze(1), kv_latent.unsqueeze(1), mask, sqrt(self.head_dim)
        )  # [B, H, T, D_c]

        # Move T before H so flatten merges only the head and latent axes.
        output = output.movedim(1, 2).flatten(2)  # [B, T, H * D_c]
        output = self.w_o(output)
        return (output, kv_latent)


class MultiHeadLatentAttentionV3(nn.Module):
    """Multi-head latent attention with absorbed projections and decoupled RoPE.

    Applying RoPE in a separate branch keeps the content projections
    independent of position, so V2's matrix absorption still applies.
    Each head has its own rotary query. All heads share one rotary key per token.
    Concatenating the two branches adds their dot products before softmax.

    Args:
        hidden_size: Input and output width. Must be divisible by num_heads.
        num_heads: Number of query heads.
        q_latent_dim: Width of the query representation shared by both branches.
        kv_latent_dim: Width D_kv of each token's shared KV latent vector.
        rope_dim: Even width D_r of each rotary query and the shared rotary key.
        max_seq_len: Maximum total number of cached and current tokens.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        q_latent_dim: int,
        kv_latent_dim: int,
        rope_dim: int,
        max_seq_len: int,
    ) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_latent_dim = q_latent_dim
        self.kv_latent_dim = kv_latent_dim
        self.w_dkv = nn.Linear(hidden_size, kv_latent_dim, bias=False)
        self.w_dq = nn.Linear(hidden_size, q_latent_dim, bias=False)
        self.w_uqk = nn.Linear(q_latent_dim, num_heads * kv_latent_dim, bias=False)
        self.w_qr = nn.Linear(q_latent_dim, num_heads * rope_dim, bias=False)
        self.w_kr = nn.Linear(hidden_size, rope_dim, bias=False)
        self.w_o = nn.Linear(num_heads * kv_latent_dim, hidden_size, bias=False)
        self.rope = RotaryEmbedding(rope_dim, max_seq_len)
        self.rope_dim = rope_dim
        self.attention = Attention()

    def forward(
        self,
        hidden: Tensor,
        mask: Tensor | None = None,
        past_kv_cache: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Attend to the prefix and append the current tokens to the cache.

        Args:
            hidden: Current token representations of shape [B, T, hidden_size].
            mask: Boolean mask broadcastable to [B, H, T, T_kv].
                True allows a query to attend to a key.
            past_kv_cache: Previous cache of shape [B, T_past, D_kv + D_r].
                Each row holds the KV latent vector followed by the rotated key.

        Returns:
            output: Representations of the current tokens, [B, T, hidden_size].
            cache: Updated cache of shape [B, T_kv, D_kv + D_r].
        """
        hidden_size = hidden.size(dim=-1)
        assert hidden_size == self.hidden_size, "input shape mismatches"
        # Cached keys are already rotated. Only new tokens need positions.
        offset = past_kv_cache.size(1) if past_kv_cache is not None else 0
        positions = torch.arange(offset, offset + hidden.size(1), device=hidden.device)

        # Split both projections into heads before pairing each head's features.
        q_latent = self.w_dq(hidden)
        q_c = (
            self.w_uqk(q_latent)
            .unflatten(-1, (self.num_heads, self.kv_latent_dim))
            .movedim(2, 1)
        )  # [B, H, T_q, D_kv]
        q_r = self.rope(
            self.w_qr(q_latent)
            .unflatten(-1, (self.num_heads, self.rope_dim))
            .movedim(2, 1),
            positions,
        )  # [B, H, T_q, D_r]
        q = torch.concat((q_c, q_r), dim=-1)  # [B, H, T, D_kv + D_r]

        # Pack features along the last axis, then append tokens along the time axis.
        kv_latent = self.w_dkv(hidden)  # [B, T, D_kv]
        k_r = self.rope(self.w_kr(hidden), positions)  # [B, T, D_r]
        cache = torch.concat((kv_latent, k_r), dim=-1)  # [B, T, D_kv + D_r]
        if past_kv_cache is not None:
            cache = torch.concat((past_kv_cache, cache), dim=1)  # [B, T_kv, D_kv + D_r]

        # All heads share the full prefix. Only the latent features serve as values.
        k = cache.unsqueeze(1)  # [B, 1, T_kv, D_kv + D_r]
        v = k[..., : self.kv_latent_dim]  # [B, 1, T_kv, D_kv]

        # Absorption preserves dot products, so keep the divisor sqrt(D_h + D_r).
        output = self.w_o(
            self.attention(
                q,
                k,
                v,
                mask=mask,
                scale=sqrt(self.head_dim + self.rope_dim),
            )
            .movedim(1, 2)
            .flatten(2)
        )
        return output, cache
