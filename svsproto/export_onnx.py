"""ONNX export for the rectified flow acoustic model and CPU RTF benchmarking."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from svsproto.config import Config
from svsproto.data.dataset import FeatureStats
from svsproto.data.phonemes import PhonemeVocab
from svsproto.model.flow_matching import ONNXAcousticFlowWrapper, RectifiedFlowAcousticModel
from svsproto.vocoder.nsf_hifigan import NsfHifiGanVocoder


def export_and_benchmark(
    ckpt_path: Path,
    out_dir: Path,
    steps: int = 4,
    solver: str = "euler",
    vocoder_dir: Path | None = None,
    benchmark_sec: float = 5.0,
    iters: int = 10,
    num_threads: int = 0,
    cfg_scale: float | None = None,
) -> dict[str, Any]:
    """Export EMA acoustic model to ONNX, verify parity against PyTorch, and benchmark CPU RTF."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = Config.from_dict(ckpt["config"])
    vocab = PhonemeVocab(ckpt["vocab"])
    stats = FeatureStats.from_dict(ckpt["stats"])

    model = RectifiedFlowAcousticModel(len(vocab), cfg.audio.n_mels, cfg.model).eval()
    model.load_state_dict(ckpt.get("ema", ckpt["model"]))

    wrapper = ONNXAcousticFlowWrapper(
        model=model,
        mel_mean=torch.from_numpy(stats.mel_mean),
        mel_std=torch.from_numpy(stats.mel_std),
        steps=steps,
        solver=solver,
        cfg_scale=cfg_scale,
    ).eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"acoustic_{solver}_{steps}step.onnx"
    meta_path = out_dir / "meta.json"

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {"config": cfg.to_dict(), "vocab": vocab.id_to_token, "stats": stats.to_dict()},
            f,
            indent=2,
        )

    t_dummy = 128
    ph_ids = torch.randint(0, len(vocab), (1, t_dummy), dtype=torch.long)
    ph_pos = torch.rand(1, t_dummy, dtype=torch.float32)
    ph_dur_log = torch.rand(1, t_dummy, dtype=torch.float32)
    controls = torch.randn(1, cfg.model.n_controls, t_dummy, dtype=torch.float32)
    noise = torch.randn(1, cfg.audio.n_mels, t_dummy, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (ph_ids, ph_pos, ph_dur_log, controls, noise),
        str(onnx_path),
        input_names=["ph_ids", "ph_pos", "ph_dur_log", "controls", "noise"],
        output_names=["mel"],
        dynamic_axes={
            "ph_ids": {0: "batch", 1: "n_frames"},
            "ph_pos": {0: "batch", 1: "n_frames"},
            "ph_dur_log": {0: "batch", 1: "n_frames"},
            "controls": {0: "batch", 2: "n_frames"},
            "noise": {0: "batch", 2: "n_frames"},
            "mel": {0: "batch", 2: "n_frames"},
        },
        opset_version=17,
        dynamo=False,
    )

    sess_opts = ort.SessionOptions()
    if num_threads > 0:
        sess_opts.intra_op_num_threads = num_threads
        sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    # Verify parity across two distinct lengths to confirm dynamic axes work properly
    max_abs_diff = 0.0
    for t_test in (100, int(round(benchmark_sec * cfg.audio.frame_rate))):
        t_ph_ids = torch.randint(0, len(vocab), (1, t_test), dtype=torch.long)
        t_ph_pos = torch.rand(1, t_test, dtype=torch.float32)
        t_ph_dur = torch.rand(1, t_test, dtype=torch.float32)
        t_ctrl = torch.randn(1, cfg.model.n_controls, t_test, dtype=torch.float32)
        t_noise = torch.randn(1, cfg.audio.n_mels, t_test, dtype=torch.float32)

        with torch.no_grad():
            pt_out = wrapper(t_ph_ids, t_ph_pos, t_ph_dur, t_ctrl, t_noise).numpy()

        ort_out = sess.run(
            None,
            {
                "ph_ids": t_ph_ids.numpy(),
                "ph_pos": t_ph_pos.numpy(),
                "ph_dur_log": t_ph_dur.numpy(),
                "controls": t_ctrl.numpy(),
                "noise": t_noise.numpy(),
            },
        )[0]
        diff = float(np.max(np.abs(pt_out - ort_out)))
        max_abs_diff = max(max_abs_diff, diff)
        if diff >= 1e-3:
            raise AssertionError(f"ONNX parity check failed at T={t_test}: max_abs_diff={diff}")

    # Benchmark acoustic ONNX on benchmark_sec duration
    t_bench = int(round(benchmark_sec * cfg.audio.frame_rate))
    bench_feed = {
        "ph_ids": np.zeros((1, t_bench), dtype=np.int64),
        "ph_pos": np.linspace(0.0, 1.0, t_bench, dtype=np.float32)[None, :],
        "ph_dur_log": np.full((1, t_bench), 0.2, dtype=np.float32),
        "controls": np.zeros((1, cfg.model.n_controls, t_bench), dtype=np.float32),
        "noise": np.random.default_rng(0).standard_normal((1, cfg.audio.n_mels, t_bench)).astype(np.float32),
    }

    # Warmup
    mel_out = sess.run(None, bench_feed)[0]
    t0 = time.perf_counter()
    for _ in range(iters):
        mel_out = sess.run(None, bench_feed)[0]
    acoustic_sec = (time.perf_counter() - t0) / float(iters)
    acoustic_rtf = acoustic_sec / benchmark_sec

    result: dict[str, Any] = {
        "onnx_path": str(onnx_path),
        "meta_path": str(meta_path),
        "cfg_scale": wrapper.cfg_scale,
        "max_abs_diff": max_abs_diff,
        "benchmark_sec": benchmark_sec,
        "n_frames": t_bench,
        "acoustic_ms": acoustic_sec * 1000.0,
        "acoustic_rtf": acoustic_rtf,
        "vocoder_ms": None,
        "vocoder_rtf": None,
        "combined_rtf": acoustic_rtf,
    }

    if vocoder_dir is not None:
        vocoder = NsfHifiGanVocoder(vocoder_dir, device="cpu", num_threads=num_threads)
        vocoder.validate_audio_config(cfg.audio)
        f0_dummy = np.full(t_bench, 220.0, dtype=np.float32)
        mel_2d = mel_out[0]
        # Warmup
        _ = vocoder.infer(mel_2d, f0_dummy)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = vocoder.infer(mel_2d, f0_dummy)
        voc_sec = (time.perf_counter() - t0) / float(iters)
        voc_rtf = voc_sec / benchmark_sec
        result["vocoder_ms"] = voc_sec * 1000.0
        result["vocoder_rtf"] = voc_rtf
        result["combined_rtf"] = acoustic_rtf + voc_rtf

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Export acoustic model to ONNX and benchmark CPU RTF.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--solver", type=str, default="euler", choices=["euler", "midpoint"])
    parser.add_argument("--vocoder-dir", type=Path, default=None)
    parser.add_argument("--benchmark-sec", type=float, default=5.0)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--cfg-scale", type=float, default=None)
    args = parser.parse_args()

    res = export_and_benchmark(
        ckpt_path=args.ckpt,
        out_dir=args.out_dir,
        steps=args.steps,
        solver=args.solver,
        vocoder_dir=args.vocoder_dir,
        benchmark_sec=args.benchmark_sec,
        iters=args.iters,
        num_threads=args.threads,
        cfg_scale=args.cfg_scale,
    )
    print(f"Exported ONNX: {res['onnx_path']}")
    print(f"PyTorch vs ONNX max_abs_diff: {res['max_abs_diff']:.2e}")
    print(f"Acoustic CPU ({res['benchmark_sec']:.1f}s audio): {res['acoustic_ms']:.1f} ms (RTF={res['acoustic_rtf']:.4f})")
    if res["vocoder_rtf"] is not None:
        print(f"Vocoder  CPU ({res['benchmark_sec']:.1f}s audio): {res['vocoder_ms']:.1f} ms (RTF={res['vocoder_rtf']:.4f})")
        print(f"Combined CPU RTF: {res['combined_rtf']:.4f} (target < 0.20)")


if __name__ == "__main__":
    main()
