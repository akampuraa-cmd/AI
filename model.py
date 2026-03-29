"""Decoder-only GPT transformer built from scratch in PyTorch.

Every component (attention, layer norm, positional embeddings, feed-forward)
is implemented manually -- no nn.TransformerDecoder.

Supports both learned positional embeddings and Rotary Position Embeddings (RoPE).
"""

import logging
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config, ModelConfig

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------


class LayerNorm(nn.Module):
    """Layer Normalization (no bias variant supported)."""

    def __init__(self, d_model: int, bias: bool = False, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model)) if bias else None
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        out = (x - mean) / torch.sqrt(var + self.eps)
        out = out * self.weight
        if self.bias is not None:
            out = out + self.bias
        return out


# ----------------------------------------------------------------------
# Rotary Position Embeddings (RoPE)
# ----------------------------------------------------------------------


class RotaryPositionEmbedding(nn.Module):
    """Rotary Position Embeddings (RoPE).

    Encodes position information by rotating pairs of dimensions in the
    query and key vectors. This allows the attention score between two
    tokens to depend on their *relative* distance, not absolute position.

    Key advantages over learned positional embeddings:
    - Better generalization to sequence lengths unseen during training
    - Relative position awareness decays gracefully with distance
    - No extra learned parameters

    Reference: Su et al., "RoFormer: Enhanced Transformer with Rotary
    Position Embedding" (2021). https://arxiv.org/abs/2104.09864
    """

    def __init__(self, head_dim: int, max_seq_len: int = 4096, theta: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        # Precompute the frequency bands
        # Each pair of dimensions gets a different frequency
        # freqs[i] = 1 / (theta^(2i/d)) for i in [0, d/2)
        freqs = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("freqs", freqs)  # (head_dim / 2,)

        # Precompute cos/sin for all positions up to max_seq_len
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        angles = torch.outer(positions, freqs)  # (max_seq_len, head_dim / 2)
        self.register_buffer("cos_cached", angles.cos())  # (max_seq_len, head_dim / 2)
        self.register_buffer("sin_cached", angles.sin())  # (max_seq_len, head_dim / 2)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply rotary embeddings to query and key tensors.

        Args:
            q: (B, n_heads, T, head_dim)
            k: (B, n_heads, T, head_dim)
            offset: Position offset (for KV-cache / incremental decoding)

        Returns:
            Rotated (q, k) with same shapes.
        """
        T = q.size(2)
        cos = self.cos_cached[offset : offset + T].unsqueeze(0).unsqueeze(0)  # (1, 1, T, hd/2)
        sin = self.sin_cached[offset : offset + T].unsqueeze(0).unsqueeze(0)  # (1, 1, T, hd/2)

        q_rot = self._rotate(q, cos, sin)
        k_rot = self._rotate(k, cos, sin)
        return q_rot, k_rot

    @staticmethod
    def _rotate(
        x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        """Apply the rotation to a tensor.

        Splits the last dimension into pairs, rotates each pair by the
        corresponding angle, and reassembles.
        """
        # Split into even and odd dimensions
        x1 = x[..., 0::2]  # (B, nh, T, hd/2)
        x2 = x[..., 1::2]  # (B, nh, T, hd/2)

        # Apply rotation: [x1, x2] -> [x1*cos - x2*sin, x1*sin + x2*cos]
        rotated_x1 = x1 * cos - x2 * sin
        rotated_x2 = x1 * sin + x2 * cos

        # Interleave back: stack on last dim then reshape
        out = torch.stack([rotated_x1, rotated_x2], dim=-1)
        return out.flatten(-2)  # (B, nh, T, hd)


# ----------------------------------------------------------------------
# Attention
# ----------------------------------------------------------------------


class CausalSelfAttention(nn.Module):
    """Multi-head causal (masked) self-attention.

    Supports both learned positional embeddings (applied externally) and
    RoPE (applied internally to Q and K).
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0, (
            f"d_model ({cfg.d_model}) must be divisible by n_heads ({cfg.n_heads})"
        )
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.d_model = cfg.d_model
        self.use_rope = cfg.use_rope

        # Combined QKV projection for efficiency
        self.qkv_proj = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=cfg.bias)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

        # RoPE (if enabled)
        if self.use_rope:
            self.rope = RotaryPositionEmbedding(
                head_dim=self.head_dim,
                max_seq_len=cfg.context_length * 4,  # allow some extrapolation
                theta=cfg.rope_theta,
            )

        # Causal mask (upper-triangular)
        mask = torch.triu(
            torch.ones(cfg.context_length, cfg.context_length, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("mask", mask)  # (T, T)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # Project to Q, K, V
        qkv = self.qkv_proj(x)  # (B, T, 3*C)
        q, k, v = qkv.split(self.d_model, dim=-1)

        # Reshape to (B, n_heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE to Q and K if enabled
        if self.use_rope:
            q, k = self.rope(q, k)

        # Scaled dot-product attention
        scale = math.sqrt(self.head_dim)
        attn = (q @ k.transpose(-2, -1)) / scale  # (B, nh, T, T)

        # Apply causal mask
        attn = attn.masked_fill(self.mask[:T, :T], float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        # Weighted sum
        out = attn @ v  # (B, nh, T, hd)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.out_proj(out))
        return out


class FeedForward(nn.Module):
    """Position-wise feed-forward network with GELU activation."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.bias)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """Single transformer decoder block (pre-norm architecture)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln1 = LayerNorm(cfg.d_model, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = LayerNorm(cfg.d_model, bias=cfg.bias)
        self.ffn = FeedForward(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


# ----------------------------------------------------------------------
# Full model
# ----------------------------------------------------------------------


class MicroGPT(nn.Module):
    """Decoder-only GPT language model.

    Supports two positional encoding strategies:
    - Learned positional embeddings (use_rope=False): Traditional approach,
      limited to context_length seen during training.
    - Rotary Position Embeddings (use_rope=True): Encodes relative position
      via rotation, generalizes better to longer sequences.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Token embedding
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_dropout = nn.Dropout(cfg.dropout)

        # Positional embedding (only used when RoPE is disabled)
        if not cfg.use_rope:
            self.pos_emb = nn.Embedding(cfg.context_length, cfg.d_model)
        else:
            self.pos_emb = None

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )

        # Final layer norm + output projection
        self.ln_f = LayerNorm(cfg.d_model, bias=cfg.bias)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Weight tying: share weights between token embedding and output head
        self.head.weight = self.token_emb.weight

        # Initialize weights
        self.apply(self._init_weights)
        # Scale residual projections per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith("out_proj.weight") or pn.endswith("fc2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

        logger.info(
            "MicroGPT initialized (RoPE=%s): %s",
            cfg.use_rope,
            self.count_parameters(verbose=False),
        )

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @classmethod
    def from_config(cls, config: Config) -> "MicroGPT":
        """Build a model from a full Config object."""
        return cls(config.model)

    def count_parameters(self, verbose: bool = True) -> str:
        """Print and return a parameter-count breakdown."""
        total = sum(p.numel() for p in self.parameters())
        lines = []
        if verbose:
            for name, param in self.named_parameters():
                lines.append(f"  {name:50s} {param.numel():>12,}")
            lines.append(f"  {'TOTAL':50s} {total:>12,}")
            logger.info("Parameter breakdown:\n%s", "\n".join(lines))
        return f"{total:,} parameters"

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> tuple:
        """Forward pass.

        Args:
            input_ids: (B, T) token IDs.
            targets: (B, T) target IDs for loss computation.

        Returns:
            (logits, loss) where loss is None if targets not provided.
        """
        B, T = input_ids.shape
        assert T <= self.cfg.context_length, (
            f"Sequence length {T} exceeds context_length {self.cfg.context_length}"
        )

        device = input_ids.device

        tok_emb = self.token_emb(input_ids)  # (B, T, d_model)

        if self.pos_emb is not None:
            # Learned positional embeddings
            positions = torch.arange(0, T, dtype=torch.long, device=device)
            pos_emb = self.pos_emb(positions)  # (T, d_model)
            x = self.emb_dropout(tok_emb + pos_emb)
        else:
            # RoPE: no additive positional embedding; rotation is applied
            # inside each attention layer
            x = self.emb_dropout(tok_emb)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=0,  # ignore PAD (id=0)
            )

        return logits, loss
