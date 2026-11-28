"""Frame-level conditioning encoder for phonemes and explicit control curves."""

from __future__ import annotations

import torch
import torch.nn as nn

from svsproto.model.backbone import ConvNeXtBlock1D


class ConditioningEncoder(nn.Module):
    """Fuse discrete phoneme IDs, timing features, and continuous vocal control curves."""

    def __init__(
        self,
        vocab_size: int,
        cond_dim: int = 256,
        n_controls: int = 5,
        num_layers: int = 2,
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        self.ph_emb = nn.Embedding(vocab_size, cond_dim, padding_idx=0)
        self.dur_proj = nn.Linear(2, cond_dim)
        self.ctrl_proj = nn.Linear(n_controls, cond_dim)
        self.in_norm = nn.LayerNorm(cond_dim)
        self.blocks = nn.ModuleList(
            [
                ConvNeXtBlock1D(dim=cond_dim, kernel_size=kernel_size, mlp_ratio=2.5, cond_dim=None)
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        ph_ids: torch.Tensor,  # [B, T]
        ph_pos: torch.Tensor,  # [B, T]
        ph_dur_log: torch.Tensor,  # [B, T]
        controls: torch.Tensor,  # [B, 5, T]
    ) -> torch.Tensor:
        """Encode inputs into `[B, cond_dim, T]` conditioning tensor."""
        ph_e = self.ph_emb(ph_ids)  # [B, T, C]
        dur_in = torch.stack([ph_pos, ph_dur_log], dim=-1)  # [B, T, 2]
        dur_e = self.dur_proj(dur_in)  # [B, T, C]
        ctrl_e = self.ctrl_proj(controls.transpose(1, 2))  # [B, T, C]

        h = self.in_norm(ph_e + dur_e + ctrl_e).transpose(1, 2)  # [B, C, T]
        for blk in self.blocks:
            h = blk(h, t_emb=None)
        return h
