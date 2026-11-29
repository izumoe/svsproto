"""Training script for the rectified flow acoustic model."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from svsproto.config import Config, load_config
from svsproto.data.dataset import CachedSVSDataset, FeatureStats, collate_svs_batch
from svsproto.data.phonemes import PhonemeVocab
from svsproto.features.controls import extract_breathiness_and_tension
from svsproto.features.mel import compute_mel_and_mag, save_audio
from svsproto.model.flow_matching import RectifiedFlowAcousticModel
from svsproto.vocoder.nsf_hifigan import NsfHifiGanVocoder


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def build_lr_lambda(warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def _format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _create_tb_writer(tb_dir: Path) -> Any | None:
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        return None
    tb_dir.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir=str(tb_dir))


def _init_trackio(
    project: str | None,
    space_id: str | None,
    run_name: str | None,
    cfg: Config,
) -> Any | None:
    if not project:
        return None
    try:
        import trackio
    except ImportError as exc:
        raise ImportError(
            "Install trackio with `pip install trackio` to use --trackio-project."
        ) from exc

    init_kwargs: dict[str, Any] = {"project": project, "config": cfg.to_dict()}
    if run_name:
        init_kwargs["name"] = run_name
    if space_id:
        init_kwargs["space_id"] = space_id
    trackio.init(**init_kwargs)
    return trackio


def _controls_to_f0_hz(controls_norm: np.ndarray, stats: FeatureStats) -> np.ndarray:
    """Recover F0 in Hz from normalized `[5, T]` controls."""
    log_f0 = controls_norm[0] * stats.ctrl_std[0] + stats.ctrl_mean[0]
    uv = controls_norm[1] > 0.5
    f0_hz = 440.0 * np.power(2.0, log_f0)
    return np.where(uv, f0_hz, 0.0).astype(np.float32)


def _save_mel_diff_png(path: Path, mel_gt: np.ndarray, mel_pred: np.ndarray) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    diff = np.abs(mel_gt - mel_pred)
    vmin = float(min(mel_gt.min(), mel_pred.min()))
    vmax = float(max(mel_gt.max(), mel_pred.max()))
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].imshow(mel_gt, aspect="auto", origin="lower", vmin=vmin, vmax=vmax)
    axes[0].set_title("GT Mel")
    axes[1].imshow(mel_pred, aspect="auto", origin="lower", vmin=vmin, vmax=vmax)
    axes[1].set_title("Pred Mel (4-step Euler)")
    axes[2].imshow(diff, aspect="auto", origin="lower", vmin=0.0, vmax=max(float(diff.max()), 1e-3))
    axes[2].set_title("|GT - Pred|")
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


@torch.no_grad()
def evaluate_and_render(
    ema_model: RectifiedFlowAcousticModel,
    val_loader: DataLoader,
    stats: FeatureStats,
    cfg: Config,
    device: torch.device,
    out_dir: Path,
    step: int,
    vocoder: NsfHifiGanVocoder | None = None,
    writer: Any | None = None,
    trackio_mod: Any | None = None,
    render_media: bool = True,
) -> dict[str, float]:
    ema_model.eval()
    total_flow_loss = 0.0
    n_batches = 0
    step_l1: dict[int, list[float]] = {2: [], 4: [], 8: []}
    low_l1: list[float] = []
    high_l1: list[float] = []
    sample_batch: dict[str, Any] | None = None
    val_cfg_scale = cfg.model.cfg_scale if cfg.model.cond_drop_prob > 0.0 else 1.0

    for b_idx, batch in enumerate(val_loader):
        mel = batch["mel"].to(device)
        ph_ids = batch["ph_ids"].to(device)
        ph_pos = batch["ph_pos"].to(device)
        ph_dur_log = batch["ph_dur_log"].to(device)
        controls = batch["controls"].to(device)
        mask = batch["mask"].to(device)

        loss, _ = ema_model.compute_loss(mel, ph_ids, ph_pos, ph_dur_log, controls, mask)
        total_flow_loss += float(loss)
        n_batches += 1

        if b_idx == 0:
            sample_batch = batch
            gen = torch.Generator(device=device).manual_seed(cfg.train.seed)
            fixed_noise = torch.randn(mel.shape, generator=gen, device=device, dtype=mel.dtype)
            mask_f = mask[:, None, :].to(mel.dtype)
            n_mels = mel.shape[1]
            half_bins = n_mels // 2
            denom = mask_f.sum() * n_mels + 1e-8
            for n_steps in (2, 4, 8):
                pred = ema_model.sample(
                    ph_ids,
                    ph_pos,
                    ph_dur_log,
                    controls,
                    steps=n_steps,
                    solver="euler",
                    noise=fixed_noise,
                    cfg_scale=val_cfg_scale,
                )
                abs_err = torch.abs(pred - mel) * mask_f
                step_l1[n_steps].append(float(abs_err.sum() / denom))
                if n_steps == 4:
                    low_l1.append(float(abs_err[:, :half_bins, :].sum() / (mask_f.sum() * half_bins + 1e-8)))
                    high_bins = n_mels - half_bins
                    high_l1.append(float(abs_err[:, half_bins:, :].sum() / (mask_f.sum() * high_bins + 1e-8)))

    metrics = {
        "val_flow_loss": total_flow_loss / max(1, n_batches),
        "val_mel_l1_2step": float(np.mean(step_l1[2])) if step_l1[2] else 0.0,
        "val_mel_l1_4step": float(np.mean(step_l1[4])) if step_l1[4] else 0.0,
        "val_mel_l1_8step": float(np.mean(step_l1[8])) if step_l1[8] else 0.0,
        "val_mel_l1_4step_low": float(np.mean(low_l1)) if low_l1 else 0.0,
        "val_mel_l1_4step_high": float(np.mean(high_l1)) if high_l1 else 0.0,
    }

    if render_media and vocoder is not None and sample_batch is not None:
        sample_dir = out_dir / "samples" / f"step_{step:06d}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        t_len = int(sample_batch["lengths"][0].item())
        mel_gt = stats.denormalize_mel(sample_batch["mel"][0, :, :t_len].numpy())
        ctrl_np = sample_batch["controls"][0, :, :t_len].numpy()
        f0_gt = _controls_to_f0_hz(ctrl_np, stats)
        gt_wav = vocoder.infer(mel_gt, f0_gt)
        save_audio(sample_dir / "gt_vocoder.wav", gt_wav, cfg.audio.sample_rate)
        if writer is not None:
            writer.add_audio("val/gt_vocoder", torch.from_numpy(gt_wav).unsqueeze(0), step, sample_rate=cfg.audio.sample_rate)
        trackio_media: dict[str, Any] = {}
        if trackio_mod is not None:
            trackio_media["val/gt_vocoder"] = trackio_mod.Audio(
                gt_wav, sample_rate=cfg.audio.sample_rate, format="wav"
            )

        ph_ids_1 = sample_batch["ph_ids"][:1, :t_len].to(device)
        ph_pos_1 = sample_batch["ph_pos"][:1, :t_len].to(device)
        ph_dur_1 = sample_batch["ph_dur_log"][:1, :t_len].to(device)
        ctrl_1 = sample_batch["controls"][:1, :, :t_len].to(device)

        gen = torch.Generator(device=device).manual_seed(cfg.train.seed)
        noise_1 = torch.randn(1, cfg.audio.n_mels, t_len, generator=gen, device=device)

        pred_4_mel: np.ndarray | None = None
        pred_4_wav: np.ndarray | None = None
        for n_steps in (2, 4, 8):
            pred_norm = ema_model.sample(
                ph_ids_1,
                ph_pos_1,
                ph_dur_1,
                ctrl_1,
                steps=n_steps,
                solver="euler",
                noise=noise_1,
                cfg_scale=val_cfg_scale,
            )
            pred_mel = stats.denormalize_mel(pred_norm[0].cpu().numpy())
            pred_wav = vocoder.infer(pred_mel, f0_gt)
            if n_steps == 4:
                pred_4_mel = pred_mel
                pred_4_wav = pred_wav
            save_audio(sample_dir / f"pred_{n_steps}step.wav", pred_wav, cfg.audio.sample_rate)
            if writer is not None:
                writer.add_audio(f"val/pred_{n_steps}step", torch.from_numpy(pred_wav).unsqueeze(0), step, sample_rate=cfg.audio.sample_rate)
            if trackio_mod is not None:
                trackio_media[f"val/pred_{n_steps}step"] = trackio_mod.Audio(
                    pred_wav, sample_rate=cfg.audio.sample_rate, format="wav"
                )

        pred_mid_norm = ema_model.sample(
            ph_ids_1,
            ph_pos_1,
            ph_dur_1,
            ctrl_1,
            steps=8,
            solver="midpoint",
            noise=noise_1,
            cfg_scale=val_cfg_scale,
        )
        pred_mid_mel = stats.denormalize_mel(pred_mid_norm[0].cpu().numpy())
        pred_mid_wav = vocoder.infer(pred_mid_mel, f0_gt)
        save_audio(sample_dir / "pred_8step_midpoint.wav", pred_mid_wav, cfg.audio.sample_rate)
        if writer is not None:
            writer.add_audio("val/pred_8step_midpoint", torch.from_numpy(pred_mid_wav).unsqueeze(0), step, sample_rate=cfg.audio.sample_rate)
        if trackio_mod is not None:
            trackio_media["val/pred_8step_midpoint"] = trackio_mod.Audio(
                pred_mid_wav, sample_rate=cfg.audio.sample_rate, format="wav"
            )

        if pred_4_mel is not None:
            diff_png = sample_dir / "mel_diff.png"
            if _save_mel_diff_png(diff_png, mel_gt, pred_4_mel) and trackio_mod is not None:
                trackio_media["val/mel_diff"] = trackio_mod.Image(str(diff_png))

        # Independent slider sweeps at 4 steps (masked to voiced frames so unvoiced/pause stays clean)
        uv_mask = (ctrl_1[:, 1:2, :] > 0.5).to(ctrl_1.dtype)
        sweeps = [
            ("pitch_+3st", 0, (3.0 / 12.0) / stats.ctrl_std[0], 3.0),
            ("breathiness_+6dB", 3, 6.0 / stats.ctrl_std[3], 0.0),
            ("tension_+1.5", 4, 1.5 / stats.ctrl_std[4], 0.0),
        ]
        sweep_wavs: dict[str, np.ndarray] = {}
        for label, c_idx, delta_norm, semi in sweeps:
            sw_ctrl = ctrl_1.clone()
            sw_ctrl[:, c_idx : c_idx + 1, :] = sw_ctrl[:, c_idx : c_idx + 1, :] + float(delta_norm) * uv_mask
            sw_norm = ema_model.sample(
                ph_ids_1,
                ph_pos_1,
                ph_dur_1,
                sw_ctrl,
                steps=4,
                solver="euler",
                noise=noise_1,
                cfg_scale=val_cfg_scale,
            )
            sw_mel = stats.denormalize_mel(sw_norm[0].cpu().numpy())
            sw_f0 = np.where(f0_gt > 0, f0_gt * (2.0 ** (semi / 12.0)), 0.0).astype(np.float32)
            sw_wav = vocoder.infer(sw_mel, sw_f0)
            sweep_wavs[label] = sw_wav
            save_audio(sample_dir / f"sweep_{label}.wav", sw_wav, cfg.audio.sample_rate)
            if writer is not None:
                writer.add_audio(f"val/sweep_{label}", torch.from_numpy(sw_wav).unsqueeze(0), step, sample_rate=cfg.audio.sample_rate)
            if trackio_mod is not None:
                trackio_media[f"val/sweep_{label}"] = trackio_mod.Audio(
                    sw_wav, sample_rate=cfg.audio.sample_rate, format="wav"
                )

        if pred_4_wav is not None and "breathiness_+6dB" in sweep_wavs and "tension_+1.5" in sweep_wavs:
            def _extract_bt(wav_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                _, mag = compute_mel_and_mag(wav_arr, cfg.audio)
                n_cmp = min(mag.shape[1], f0_gt.shape[0])
                return extract_breathiness_and_tension(
                    mag[:, :n_cmp],
                    f0_gt[:n_cmp],
                    cfg.audio.sample_rate,
                    cfg.audio.n_fft,
                    cfg.audio.fmax,
                    breath_min_db=cfg.features.breathiness_min_db,
                    breath_max_db=cfg.features.breathiness_max_db,
                    tension_min=cfg.features.tension_min,
                    tension_max=cfg.features.tension_max,
                )

            b_base, t_base = _extract_bt(pred_4_wav)
            b_sw_b, t_sw_b = _extract_bt(sweep_wavs["breathiness_+6dB"])
            b_sw_t, t_sw_t = _extract_bt(sweep_wavs["tension_+1.5"])
            n_cmp = min(b_base.shape[0], b_sw_b.shape[0], b_sw_t.shape[0])
            voiced = f0_gt[:n_cmp] > 0.0
            if np.any(voiced):
                metrics["val_sweep_delta_breath"] = float(np.mean(b_sw_b[:n_cmp][voiced] - b_base[:n_cmp][voiced]))
                metrics["val_sweep_leak_tension_from_breath"] = float(
                    np.mean(t_sw_b[:n_cmp][voiced] - t_base[:n_cmp][voiced])
                )
                metrics["val_sweep_delta_tension"] = float(np.mean(t_sw_t[:n_cmp][voiced] - t_base[:n_cmp][voiced]))
                metrics["val_sweep_leak_breath_from_tension"] = float(
                    np.mean(b_sw_t[:n_cmp][voiced] - b_base[:n_cmp][voiced])
                )

        if trackio_mod is not None and trackio_media:
            trackio_mod.log(trackio_media, step=step)

    ema_model.train()
    return metrics


def save_checkpoint(
    path: Path,
    model: RectifiedFlowAcousticModel,
    ema_model: RectifiedFlowAcousticModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    step: int,
    best_val_loss: float,
    cfg: Config,
    vocab: PhonemeVocab,
    stats: FeatureStats,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "best_val_loss": best_val_loss,
            "model": model.state_dict(),
            "ema": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "config": cfg.to_dict(),
            "vocab": vocab.id_to_token,
            "stats": stats.to_dict(),
        },
        path,
    )


def train(
    cfg: Config,
    data_dir: Path,
    out_dir: Path,
    resume: Path | None = None,
    vocoder_dir: Path | None = None,
    device_str: str = "auto",
    cache_in_ram: bool = True,
    trackio_project: str | None = None,
    trackio_space: str | None = None,
    trackio_run: str | None = None,
) -> Path:
    set_seed(cfg.train.seed)
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    vocab = PhonemeVocab.load(data_dir / "vocab.json")
    stats = FeatureStats.load(data_dir / "stats.json")

    train_ds = CachedSVSDataset(
        data_dir,
        split="train",
        max_frames=cfg.train.max_frames,
        stats=stats,
        seed=cfg.train.seed,
        cache_in_ram=cache_in_ram,
    )
    val_ds = CachedSVSDataset(
        data_dir,
        split="val",
        max_frames=None,
        stats=stats,
        seed=cfg.train.seed,
        cache_in_ram=cache_in_ram,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=min(cfg.train.batch_size, len(train_ds)),
        shuffle=True,
        num_workers=0 if cache_in_ram else cfg.train.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_svs_batch,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(cfg.train.batch_size, len(val_ds)),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_svs_batch,
    )

    model = RectifiedFlowAcousticModel(len(vocab), cfg.audio.n_mels, cfg.model).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    warmup = min(cfg.train.warmup_steps, max(1, cfg.train.total_steps // 10))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=build_lr_lambda(warmup, cfg.train.total_steps),
    )

    start_step = 0
    best_val_loss = float("inf")
    if resume is not None and resume.exists():
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_step = int(ckpt["step"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"Resumed from {resume} at step {start_step}")

    vocoder = NsfHifiGanVocoder(vocoder_dir) if vocoder_dir is not None else None
    if vocoder is not None:
        vocoder.validate_audio_config(cfg.audio)

    use_amp = bool(cfg.train.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    writer = _create_tb_writer(out_dir / "tb")
    trackio_mod = _init_trackio(trackio_project, trackio_space, trackio_run, cfg)

    train_iter = iter(train_loader)
    model.train()
    run_start = time.perf_counter()

    try:
        for step in range(start_step + 1, cfg.train.total_steps + 1):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)

            mel = batch["mel"].to(device, non_blocking=True)
            ph_ids = batch["ph_ids"].to(device, non_blocking=True)
            ph_pos = batch["ph_pos"].to(device, non_blocking=True)
            ph_dur_log = batch["ph_dur_log"].to(device, non_blocking=True)
            controls = batch["controls"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss, loss_info = model.compute_loss(mel, ph_ids, ph_pos, ph_dur_log, controls, mask)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            update_ema(ema_model, model, cfg.train.ema_decay)

            if step % cfg.train.log_every == 0 or step == 1:
                lr_cur = optimizer.param_groups[0]["lr"]
                elapsed = max(time.perf_counter() - run_start, 1e-6)
                steps_done = step - start_step
                steps_per_sec = float(steps_done) / elapsed
                eta_sec = float(cfg.train.total_steps - step) / max(steps_per_sec, 1e-6)
                print(
                    f"step={step:06d}/{cfg.train.total_steps} loss={loss_info['loss']:.4f} "
                    f"l1={loss_info['l1']:.4f} mse={loss_info['mse']:.4f} "
                    f"gnorm={grad_norm:.2f} lr={lr_cur:.2e} "
                    f"speed={steps_per_sec:.2f}it/s eta={_format_duration(eta_sec)}",
                    flush=True,
                )
                _append_jsonl(
                    metrics_path,
                    {
                        "type": "train",
                        "step": step,
                        "loss": loss_info["loss"],
                        "l1": loss_info["l1"],
                        "mse": loss_info["mse"],
                        "grad_norm": grad_norm,
                        "lr": lr_cur,
                        "steps_per_sec": round(steps_per_sec, 4),
                    },
                )
                if writer is not None:
                    writer.add_scalar("train/loss", loss_info["loss"], step)
                    writer.add_scalar("train/l1", loss_info["l1"], step)
                    writer.add_scalar("train/mse", loss_info["mse"], step)
                    writer.add_scalar("train/grad_norm", grad_norm, step)
                    writer.add_scalar("train/lr", lr_cur, step)
                if trackio_mod is not None:
                    trackio_mod.log(
                        {
                            "train/loss": loss_info["loss"],
                            "train/l1": loss_info["l1"],
                            "train/mse": loss_info["mse"],
                            "train/grad_norm": grad_norm,
                            "train/lr": lr_cur,
                            "train/steps_per_sec": round(steps_per_sec, 4),
                        },
                        step=step,
                    )

            if step % cfg.train.val_every == 0 or step == cfg.train.total_steps:
                render_media = (step % cfg.train.media_every == 0) or (step == cfg.train.total_steps)
                val_metrics = evaluate_and_render(
                    ema_model,
                    val_loader,
                    stats,
                    cfg,
                    device,
                    out_dir,
                    step,
                    vocoder=vocoder,
                    writer=writer,
                    trackio_mod=trackio_mod,
                    render_media=render_media,
                )
                print(
                    f"[VAL step={step:06d}] flow_loss={val_metrics['val_flow_loss']:.4f} "
                    f"mel_l1(2/4/8)={val_metrics['val_mel_l1_2step']:.4f}/"
                    f"{val_metrics['val_mel_l1_4step']:.4f}/{val_metrics['val_mel_l1_8step']:.4f} "
                    f"(low={val_metrics['val_mel_l1_4step_low']:.4f}/high={val_metrics['val_mel_l1_4step_high']:.4f})",
                    flush=True,
                )
                _append_jsonl(metrics_path, {"type": "val", "step": step, **val_metrics})
                if writer is not None:
                    for k, v in val_metrics.items():
                        writer.add_scalar(f"val/{k.removeprefix('val_')}", v, step)
                if trackio_mod is not None:
                    trackio_mod.log(
                        {f"val/{k.removeprefix('val_')}": v for k, v in val_metrics.items()},
                        step=step,
                    )
                if val_metrics["val_flow_loss"] < best_val_loss:
                    best_val_loss = val_metrics["val_flow_loss"]
                    save_checkpoint(
                        ckpt_dir / "best.pt",
                        model, ema_model, optimizer, scheduler, step, best_val_loss, cfg, vocab, stats,
                    )
                save_checkpoint(
                    ckpt_dir / "latest.pt",
                    model, ema_model, optimizer, scheduler, step, best_val_loss, cfg, vocab, stats,
                )

            if step % cfg.train.save_every == 0 or step == cfg.train.total_steps:
                if not (step % cfg.train.val_every == 0 or step == cfg.train.total_steps):
                    save_checkpoint(
                        ckpt_dir / "latest.pt",
                        model, ema_model, optimizer, scheduler, step, best_val_loss, cfg, vocab, stats,
                    )
                save_checkpoint(
                    ckpt_dir / f"step_{step:06d}.pt",
                    model, ema_model, optimizer, scheduler, step, best_val_loss, cfg, vocab, stats,
                )
    finally:
        if writer is not None:
            writer.close()
        if trackio_mod is not None:
            trackio_mod.finish()

    return ckpt_dir / "best.pt" if (ckpt_dir / "best.pt").exists() else ckpt_dir / "latest.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train rectified flow acoustic model.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--vocoder-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=0, help="Override total_steps")
    parser.add_argument("--batch-size", type=int, default=0, help="Override batch_size")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--no-cache-in-ram", action="store_true", help="Read .npz files from disk every step")
    parser.add_argument("--trackio-project", type=str, default=None, help="Optional Trackio project name")
    parser.add_argument("--trackio-space", type=str, default=None, help="Optional HF Space ID for Trackio sync")
    parser.add_argument("--trackio-run", type=str, default=None, help="Optional Trackio run name")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config.exists() else Config()
    if args.steps > 0:
        cfg.train.total_steps = args.steps
    if args.batch_size > 0:
        cfg.train.batch_size = args.batch_size
    if args.num_workers is not None:
        cfg.train.num_workers = args.num_workers

    best_ckpt = train(
        cfg=cfg,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        resume=args.resume,
        vocoder_dir=args.vocoder_dir,
        device_str=args.device,
        cache_in_ram=not args.no_cache_in_ram,
        trackio_project=args.trackio_project,
        trackio_space=args.trackio_space,
        trackio_run=args.trackio_run,
    )
    print(f"Training complete. Best checkpoint: {best_ckpt}")


if __name__ == "__main__":
    main()
