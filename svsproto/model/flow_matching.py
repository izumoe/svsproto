"""Rectified flow matching acoustic model and ONNX export wrapper."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from svsproto.config import ModelConfig
from svsproto.model.backbone import VelocityNet
from svsproto.model.conditioning import ConditioningEncoder


class RectifiedFlowAcousticModel(nn.Module):
    """Conditional rectified flow matching model predicting velocity `dx/dt = mel - x_0`."""

    def __init__(self, vocab_size: int, n_mels: int, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.cfg = cfg
        self.cond_encoder = ConditioningEncoder(
            vocab_size=vocab_size,
            cond_dim=cfg.cond_dim,
            n_controls=cfg.n_controls,
            num_layers=cfg.cond_layers,
            kernel_size=cfg.cond_kernel_size,
        )
        self.velocity_net = VelocityNet(
            n_mels=n_mels,
            cond_dim=cfg.cond_dim,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            kernel_size=cfg.kernel_size,
            mlp_ratio=cfg.mlp_ratio,
        )

    def _sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        if self.cfg.time_sampling == "logit_normal":
            t = torch.sigmoid(torch.randn(batch_size, device=device))
        elif self.cfg.time_sampling == "uniform":
            t = torch.rand(batch_size, device=device)
        else:
            raise ValueError(f"Unsupported time_sampling={self.cfg.time_sampling!r}")
        return torch.clamp(t, 1e-4, 1.0 - 1e-4)

    def compute_loss(
        self,
        mel: torch.Tensor,  # [B, n_mels, T]
        ph_ids: torch.Tensor,  # [B, T]
        ph_pos: torch.Tensor,  # [B, T]
        ph_dur_log: torch.Tensor,  # [B, T]
        controls: torch.Tensor,  # [B, 5, T]
        mask: torch.Tensor,  # [B, T] bool
    ) -> tuple[torch.Tensor, dict[str, float]]:
        bsz = mel.shape[0]
        device = mel.device

        x_0 = torch.randn_like(mel)
        t = self._sample_timesteps(bsz, device)
        t_view = t[:, None, None]

        x_t = (1.0 - t_view) * x_0 + t_view * mel
        v_target = mel - x_0

        cond = self.cond_encoder(ph_ids, ph_pos, ph_dur_log, controls)
        if self.training and self.cfg.cond_drop_prob > 0.0:
            keep = (torch.rand(bsz, 1, 1, device=device) >= self.cfg.cond_drop_prob).to(cond.dtype)
            cond = cond * keep

        v_pred = self.velocity_net(x_t, t, cond)

        mask_f = mask[:, None, :].to(v_pred.dtype)
        denom = mask_f.sum() * self.n_mels + 1e-8
        l1 = (torch.abs(v_pred - v_target) * mask_f).sum() / denom
        mse = (((v_pred - v_target) ** 2) * mask_f).sum() / denom
        loss = l1 + 0.5 * mse
        return loss, {"loss": float(loss.detach()), "l1": float(l1.detach()), "mse": float(mse.detach())}

    @torch.no_grad()
    def sample(
        self,
        ph_ids: torch.Tensor,
        ph_pos: torch.Tensor,
        ph_dur_log: torch.Tensor,
        controls: torch.Tensor,
        steps: int = 4,
        solver: str = "euler",
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Integrate rectified flow ODE from t=0 to t=1 in `steps` steps."""
        if steps <= 0:
            raise ValueError(f"steps must be positive, got {steps}")

        bsz, t_len = ph_ids.shape
        device = ph_ids.device
        cond = self.cond_encoder(ph_ids, ph_pos, ph_dur_log, controls)

        x = (
            noise.to(device=device, dtype=cond.dtype)
            if noise is not None
            else torch.randn(bsz, self.n_mels, t_len, device=device, dtype=cond.dtype)
        )
        dt = 1.0 / float(steps)

        for i in range(steps):
            t_cur = torch.full((bsz,), float(i) * dt, device=device, dtype=cond.dtype)
            if solver == "euler":
                v = self.velocity_net(x, t_cur, cond)
                x = x + dt * v
            elif solver == "midpoint":
                v1 = self.velocity_net(x, t_cur, cond)
                t_mid = t_cur + 0.5 * dt
                x_mid = x + 0.5 * dt * v1
                v2 = self.velocity_net(x_mid, t_mid, cond)
                x = x + dt * v2
            else:
                raise ValueError(f"Unsupported solver={solver!r}; expected 'euler' or 'midpoint'.")
        return x


class ONNXAcousticFlowWrapper(nn.Module):
    """Static-solver ONNX export wrapper outputting denormalized `[B, n_mels, T]` mel."""

    def __init__(
        self,
        model: RectifiedFlowAcousticModel,
        mel_mean: torch.Tensor,
        mel_std: torch.Tensor,
        steps: int = 4,
        solver: str = "euler",
    ) -> None:
        super().__init__()
        self.model = model
        self.steps = int(steps)
        self.solver = solver
        self.register_buffer("mel_mean", mel_mean.view(1, -1, 1).float())
        self.register_buffer("mel_std", mel_std.view(1, -1, 1).float())

    def forward(
        self,
        ph_ids: torch.Tensor,
        ph_pos: torch.Tensor,
        ph_dur_log: torch.Tensor,
        controls: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        cond = self.model.cond_encoder(ph_ids, ph_pos, ph_dur_log, controls)
        x = noise
        bsz = ph_ids.shape[0]
        dt = 1.0 / float(self.steps)

        for i in range(self.steps):
            t_cur = x.new_full((bsz,), float(i) * dt)
            if self.solver == "euler":
                v = self.model.velocity_net(x, t_cur, cond)
                x = x + dt * v
            elif self.solver == "midpoint":
                v1 = self.model.velocity_net(x, t_cur, cond)
                t_mid = t_cur + 0.5 * dt
                v2 = self.model.velocity_net(x + 0.5 * dt * v1, t_mid, cond)
                x = x + dt * v2
            else:
                raise ValueError(f"Unsupported solver={self.solver!r}")

        return x * self.mel_std + self.mel_mean
