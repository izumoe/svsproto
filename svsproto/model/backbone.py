"""Lightweight ONNX-friendly ConvNeXt-1D velocity network for rectified flow matching."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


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
