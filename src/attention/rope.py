import torch
from torch import Tensor, nn


class RotaryEmbedding(nn.Module):
    """Rotate adjacent pairs of query or key features using their token positions.

    Each pair rotates at a different frequency. Applying the same frequencies
    to queries and keys makes their dot product depend on relative position.

    Args:
        head_dim: Number of features per head. Must be even.
        max_seq_len: Number of positions to precompute, starting at zero.
        base: Base of the geometric progression of rotation frequencies.
    """

    _freq_pairs: Tensor

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        # Pair i rotates by base ** (-2 * i / head_dim) radians per position.
        inv_freq = 1.0 / base ** (
            torch.arange(0, head_dim, 2).float() / head_dim
        )  # [D_h // 2]
        positions = torch.arange(max_seq_len)
        angles = torch.outer(positions, inv_freq)  # [max_seq_len, D_h // 2]
        freq_cis = torch.polar(torch.ones_like(angles), angles)

        # Store (cos, sin) pairs so module.to(dtype=...) keeps both components.
        # The table follows the module's device and can be rebuilt on load.
        self.register_buffer(
            "_freq_pairs", torch.view_as_real(freq_cis), persistent=False
        )

    @property
    def freq_cis(self) -> Tensor:
        """Complex rotations cos(angle) + i sin(angle), [max_seq_len, D_h // 2]."""
        return torch.view_as_complex(self._freq_pairs.float())

    def forward(self, x: Tensor, positions: Tensor) -> Tensor:
        """Apply RoPE to the current tokens before caching any new keys.

        Args:
            x: Queries or keys of shape [B, H, T, D_h].
            positions: Integer indices of shape [T] in [0, max_seq_len), shared
                across the batch and heads. With T_past cached tokens, start at T_past.

        Returns:
            Rotated features with the same shape and dtype as x.
        """
        head_dim = x.size(-1)
        assert self.head_dim == head_dim
        assert head_dim % 2 == 0, "input shape mismatches"

        # BF16 has no complex counterpart. Rotate low-precision inputs in FP32.
        features = x if x.dtype == torch.float64 else x.float()
        # A complex view needs adjacent components and pair-aligned rows.
        # Transposing the head and token axes preserves this layout.
        if (
            features.stride(-1) != 1
            or features.storage_offset() % 2
            or any(stride % 2 for stride in features.stride()[:-1])
        ):
            features = features.clone(memory_format=torch.contiguous_format)
        x_complex = torch.view_as_complex(features.unflatten(-1, (-1, 2)))

        # Select only the current positions before casting a low-precision table.
        rotations = torch.view_as_complex(self._freq_pairs[positions].float())
        # [T, D_h // 2] rotations broadcast over the batch and head axes.
        output = torch.view_as_real(x_complex * rotations).flatten(-2)
        return output.to(x.dtype)
