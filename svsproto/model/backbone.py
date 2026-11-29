"""Lightweight ONNX-friendly ConvNeXt-1D velocity network for rectified flow matching."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Fourier sinusoidal embedding for flow time `t in [0, 1]`."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        half = dim // 2
        self.pad_dim = dim - 2 * half
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(1, half - 1)
        )
        self.register_buffer("freqs", freqs, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B]
        args = t[:, None] * self.freqs[None, :] * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.pad_dim > 0:
            emb = torch.nn.functional.pad(emb, (0, self.pad_dim))
        return self.mlp(emb)


class ConvNeXtBlock1D(nn.Module):
    """1D ConvNeXt residual block with optional AdaLN/FiLM time conditioning."""

    def __init__(
        self,
        dim: int,
        kernel_size: int = 7,
        mlp_ratio: float = 3.0,
        cond_dim: int | None = None,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.dwconv = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=(kernel_size // 2) * dilation,
            dilation=dilation,
            groups=dim,
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.pwconv1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(hidden, dim)
        self.gamma = nn.Parameter(1e-2 * torch.ones(dim))
        self.time_proj = nn.Linear(cond_dim, dim * 2) if cond_dim is not None else None

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, C, T]
        residual = x
        h = self.dwconv(x).transpose(1, 2)  # [B, T, C]
        h = self.norm(h)
        if self.time_proj is not None and t_emb is not None:
            scale, shift = self.time_proj(t_emb).unsqueeze(1).chunk(2, dim=-1)
            h = h * (1.0 + scale) + shift
        h = self.pwconv2(self.act(self.pwconv1(h)))
        h = h * self.gamma
        return residual + h.transpose(1, 2)


class VelocityNet(nn.Module):
    """Predicts flow velocity `v(x_t, t, cond)` for mel-spectrogram generation."""

    def __init__(
        self,
        n_mels: int = 128,
        cond_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 10,
        kernel_size: int = 7,
        mlp_ratio: float = 3.0,
        dilations: list[int] | None = None,
    ) -> None:
        super().__init__()
        dils = dilations if dilations else [1]
        self.time_emb = SinusoidalTimeEmbedding(hidden_dim)
        self.in_proj = nn.Conv1d(n_mels + cond_dim, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                ConvNeXtBlock1D(
                    dim=hidden_dim,
                    kernel_size=kernel_size,
                    mlp_ratio=mlp_ratio,
                    cond_dim=hidden_dim,
                    dilation=int(dils[i % len(dils)]),
                )
                for i in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.out_proj = nn.Conv1d(hidden_dim, n_mels, kernel_size=1)

    def forward(
        self,
        x_t: torch.Tensor,  # [B, n_mels, T]
        t: torch.Tensor,  # [B]
        cond: torch.Tensor,  # [B, cond_dim, T]
    ) -> torch.Tensor:
        t_emb = self.time_emb(t)
        h = self.in_proj(torch.cat([x_t, cond], dim=1))
        for blk in self.blocks:
            h = blk(h, t_emb)
        h = self.out_norm(h.transpose(1, 2)).transpose(1, 2)
        return self.out_proj(h)


class FreqConv2DResidual(nn.Module):
    """Residual 2D time-frequency conv preserving local harmonic spacing along mel bins."""

    def __init__(self, channels: int = 16) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, channels, kernel_size=(5, 3), padding=(2, 1))
        self.act = nn.SiLU()
        self.conv2 = nn.Conv2d(channels, 1, kernel_size=(5, 3), padding=(2, 1))
        nn.init.zeros_(self.conv2.weight)
        if self.conv2.bias is not None:
            nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, n_mels, T]
        h = self.conv2(self.act(self.conv1(x.unsqueeze(1)))).squeeze(1)
        return x + h


class RotaryEmbedding1D(nn.Module):
    """Real-arithmetic 1D RoPE for ONNX opset 17 compatibility."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, C] -> cos, sin: [1, 1, T, head_dim // 2]
        t_len = x.shape[1]
        pos = torch.arange(t_len, device=x.device, dtype=self.inv_freq.dtype)
        freqs = pos[:, None] * self.inv_freq[None, :]
        cos = torch.cos(freqs)[None, None, :, :].to(x.dtype)
        sin = torch.sin(freqs)[None, None, :, :].to(x.dtype)
        return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply real-valued rotary position embedding to `[B, H, T, D]` tensor."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class DiTBlock1D(nn.Module):
    """Diffusion Transformer block with AdaLN-Zero time conditioning, RoPE MHA, and Conv-SwiGLU."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, cond_dim: int) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.ffn_in = nn.Linear(dim, hidden * 2)
        self.ffn_dw = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.ffn_out = nn.Linear(hidden, dim)

        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, dim * 6))
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)

    def forward(
        self,
        x: torch.Tensor,  # [B, T, C]
        t_emb: torch.Tensor,  # [B, cond_dim]
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, t_len, _ = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN(t_emb).unsqueeze(1).chunk(6, dim=-1)
        )

        h = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = apply_rope(q.view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        attn_out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, t_len, self.dim)
        x = x + gate_msa * self.proj(attn_out)

        h2 = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
        g, u = self.ffn_in(h2).chunk(2, dim=-1)
        m = F.silu(g) * u
        m = self.ffn_dw(m.transpose(1, 2)).transpose(1, 2)
        return x + gate_mlp * self.ffn_out(m)


class DiTVelocityNet(nn.Module):
    """RoPE + AdaLN-Zero DiT velocity network with optional 2D time-frequency residual stem/head."""

    def __init__(
        self,
        n_mels: int = 128,
        cond_dim: int = 384,
        hidden_dim: int = 384,
        num_layers: int = 8,
        num_heads: int = 6,
        mlp_ratio: float = 2.67,
        use_2d_stem: bool = True,
    ) -> None:
        super().__init__()
        self.stem_2d = FreqConv2DResidual() if use_2d_stem else None
        self.head_2d = FreqConv2DResidual() if use_2d_stem else None

        self.time_emb = SinusoidalTimeEmbedding(hidden_dim)
        self.in_proj = nn.Conv1d(n_mels + cond_dim, hidden_dim, kernel_size=1)
        self.rope = RotaryEmbedding1D(hidden_dim // num_heads)
        self.blocks = nn.ModuleList(
            [
                DiTBlock1D(
                    dim=hidden_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    cond_dim=hidden_dim,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, hidden_dim * 2))
        nn.init.zeros_(self.final_adaLN[1].weight)
        nn.init.zeros_(self.final_adaLN[1].bias)
        self.out_proj = nn.Conv1d(hidden_dim, n_mels, kernel_size=1)

    def forward(
        self,
        x_t: torch.Tensor,  # [B, n_mels, T]
        t: torch.Tensor,  # [B]
        cond: torch.Tensor,  # [B, cond_dim, T]
    ) -> torch.Tensor:
        x_in = self.stem_2d(x_t) if self.stem_2d is not None else x_t
        h = self.in_proj(torch.cat([x_in, cond], dim=1)).transpose(1, 2)
        t_emb = self.time_emb(t)
        cos, sin = self.rope(h)
        for blk in self.blocks:
            h = blk(h, t_emb, cos, sin)
        shift, scale = self.final_adaLN(t_emb).unsqueeze(1).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        out = self.out_proj(h.transpose(1, 2))
        if self.head_2d is not None:
            out = self.head_2d(out)
        return out
