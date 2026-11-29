"""CLI synthesis from a JSON score with explicit frame-level control curves."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from svsproto.config import Config
from svsproto.data.dataset import FeatureStats
from svsproto.data.phonemes import PhonemeVocab, rasterize_phonemes
from svsproto.features.f0 import process_f0
from svsproto.features.mel import save_audio
from svsproto.model.flow_matching import RectifiedFlowAcousticModel
from svsproto.vocoder.nsf_hifigan import NsfHifiGanVocoder

_NOTE_SEMITONES = {
    "C": 0, "C#": 1, "DB": 1,
    "D": 2, "D#": 3, "EB": 3,
    "E": 4,
    "F": 5, "F#": 6, "GB": 6,
    "G": 7, "G#": 8, "AB": 8,
    "A": 9, "A#": 10, "BB": 10,
    "B": 11,
}


def note_to_hz(note: str | int | float | None) -> float:
    """Convert MIDI note number or name (e.g. 'C4', 'F#4', 60) to Hz; 0.0 if rest/None."""
    if note is None:
        return 0.0
    if isinstance(note, (int, float)):
        return float(440.0 * (2.0 ** ((float(note) - 69.0) / 12.0))) if note > 0 else 0.0
    s = note.strip().upper()
    if s in {"", "REST", "SP", "AP", "0"}:
        return 0.0
    if s.isdigit():
        midi = float(s)
        return float(440.0 * (2.0 ** ((midi - 69.0) / 12.0)))
    m = re.match(r"^([A-G][#B]?)(-?\d+)$", s)
    if not m:
        raise ValueError(f"Unrecognized note format: {note!r}")
    pitch_cls, octave = m.group(1), int(m.group(2))
    midi = (octave + 1) * 12 + _NOTE_SEMITONES[pitch_cls]
    return float(440.0 * (2.0 ** ((midi - 69.0) / 12.0)))


def _interp_curve(
    spec: Any,
    frame_times: np.ndarray,
    default_val: float,
) -> np.ndarray:
    """Interpolate scalar or `[[time_sec, val], ...]` keyframes onto `frame_times`."""
    if spec is None:
        return np.full_like(frame_times, default_val, dtype=np.float32)
    if isinstance(spec, (int, float)):
        return np.full_like(frame_times, float(spec), dtype=np.float32)
    pts = np.asarray(spec, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected scalar or [[t, v], ...] keyframes, got shape {pts.shape}")
    pts = pts[np.argsort(pts[:, 0])]
    return np.interp(frame_times, pts[:, 0], pts[:, 1]).astype(np.float32)


def prepare_score_inputs(
    score: dict[str, Any],
    cfg: Config,
    vocab: PhonemeVocab,
    stats: FeatureStats,
    pitch_shift: float = 0.0,
    energy_offset: float = 0.0,
    breathiness_offset: float = 0.0,
    tension_offset: float = 0.0,
) -> dict[str, Any]:
    """Convert a JSON score dictionary into acoustic + vocoder input arrays."""
    events = score["phonemes"]
    phonemes = [str(ev["ph"]) for ev in events]
    durations = [float(ev["dur"]) for ev in events]
    total_dur = float(sum(durations))

    sr = cfg.audio.sample_rate
    hop = cfg.audio.hop_size
    n_frames = max(1, int(round(total_dur * sr / float(hop))))
    frame_times = (np.arange(n_frames, dtype=np.float32) + 0.5) * (hop / float(sr))

    rast = rasterize_phonemes(phonemes, durations, n_frames, sr, hop, vocab)

    # Build piecewise-constant F0 from per-phoneme notes, unless explicit f0 keyframes exist
    curves = score.get("curves", {})
    if "f0_hz" in curves and isinstance(curves["f0_hz"], list):
        f0_hz = _interp_curve(curves["f0_hz"], frame_times, 0.0)
    else:
        f0_hz = np.zeros(n_frames, dtype=np.float32)
        cum_t = 0.0
        for ev in events:
            dur = float(ev["dur"])
            t0, t1 = cum_t, cum_t + dur
            cum_t = t1
            ph = str(ev["ph"])
            note_val = ev.get("note")
            hz = 0.0 if ph in {"SP", "AP", "<PAD>"} and note_val is None else note_to_hz(note_val)
            sel = (frame_times >= t0) & (frame_times < t1)
            f0_hz[sel] = hz

    total_shift = pitch_shift + float(curves.get("f0_shift_semitones", 0.0))
    if total_shift != 0.0:
        f0_hz = np.where(f0_hz > 0.0, f0_hz * (2.0 ** (total_shift / 12.0)), 0.0).astype(np.float32)

    f0_info = process_f0(f0_hz)

    default_energy = float(stats.ctrl_mean[2])
    default_breath = float(stats.ctrl_mean[3])
    default_tension = float(stats.ctrl_mean[4])

    energy = _interp_curve(curves.get("energy_db"), frame_times, default_energy)
    energy = energy + energy_offset + float(curves.get("energy_offset_db", 0.0))
    energy = np.clip(energy, cfg.features.energy_min_db, cfg.features.energy_max_db).astype(np.float32)

    breathiness = _interp_curve(curves.get("breathiness"), frame_times, default_breath)
    breathiness = breathiness + breathiness_offset + float(curves.get("breathiness_offset", 0.0))
    breathiness = np.where(f0_info["uv"] > 0.5, breathiness, cfg.features.breathiness_max_db)
    breathiness = np.clip(
        breathiness, cfg.features.breathiness_min_db, cfg.features.breathiness_max_db
    ).astype(np.float32)

    tension = _interp_curve(curves.get("tension"), frame_times, default_tension)
    tension = tension + tension_offset + float(curves.get("tension_offset", 0.0))
    tension = np.clip(tension, cfg.features.tension_min, cfg.features.tension_max).astype(np.float32)

    controls_raw = np.stack(
        [f0_info["log_f0"], f0_info["uv"], energy, breathiness, tension],
        axis=0,
    ).astype(np.float32)
    controls_norm = stats.normalize_controls(controls_raw)

    return {
        "n_frames": n_frames,
        "ph_ids": rast["ph_ids"][None, :],
        "ph_pos": rast["ph_pos"][None, :],
        "ph_dur_log": rast["ph_dur_log"][None, :],
        "controls": controls_norm[None, :, :],
        "f0_hz": f0_info["f0_hz"],
    }


def synthesize_from_score(
    score: dict[str, Any],
    vocoder_dir: Path,
    out_wav: Path,
    ckpt_path: Path | None = None,
    onnx_path: Path | None = None,
    meta_path: Path | None = None,
    steps: int = 4,
    solver: str = "euler",
    pitch_shift: float = 0.0,
    energy_offset: float = 0.0,
    breathiness_offset: float = 0.0,
    tension_offset: float = 0.0,
    seed: int = 0,
    device_str: str = "cpu",
    cfg_scale: float | None = None,
) -> Path:
    if (ckpt_path is None) == (onnx_path is None):
        raise ValueError("Provide exactly one of --ckpt or --onnx.")

    vocoder = NsfHifiGanVocoder(vocoder_dir, device=device_str)

    if ckpt_path is not None:
        device = torch.device(device_str)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = Config.from_dict(ckpt["config"])
        vocab = PhonemeVocab(ckpt["vocab"])
        stats = FeatureStats.from_dict(ckpt["stats"])
        vocoder.validate_audio_config(cfg.audio)

        model = RectifiedFlowAcousticModel(len(vocab), cfg.audio.n_mels, cfg.model).to(device)
        model.load_state_dict(ckpt.get("ema", ckpt["model"]))
        model.eval()

        inputs = prepare_score_inputs(
            score, cfg, vocab, stats, pitch_shift, energy_offset, breathiness_offset, tension_offset
        )
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal((1, cfg.audio.n_mels, inputs["n_frames"])).astype(np.float32)

        with torch.no_grad():
            mel_norm = model.sample(
                torch.from_numpy(inputs["ph_ids"]).to(device),
                torch.from_numpy(inputs["ph_pos"]).to(device),
                torch.from_numpy(inputs["ph_dur_log"]).to(device),
                torch.from_numpy(inputs["controls"]).to(device),
                steps=steps,
                solver=solver,
                noise=torch.from_numpy(noise).to(device),
                cfg_scale=cfg_scale,
            )
        mel = stats.denormalize_mel(mel_norm[0].cpu().numpy())
    else:
        assert onnx_path is not None
        meta_file = meta_path or (onnx_path.parent / "meta.json")
        if not meta_file.exists():
            raise FileNotFoundError(f"ONNX metadata file not found: {meta_file}")
        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
        cfg = Config.from_dict(meta["config"])
        vocab = PhonemeVocab(meta["vocab"])
        stats = FeatureStats.from_dict(meta["stats"])
        vocoder.validate_audio_config(cfg.audio)

        inputs = prepare_score_inputs(
            score, cfg, vocab, stats, pitch_shift, energy_offset, breathiness_offset, tension_offset
        )
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal((1, cfg.audio.n_mels, inputs["n_frames"])).astype(np.float32)

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        mel = sess.run(
            None,
            {
                "ph_ids": inputs["ph_ids"].astype(np.int64),
                "ph_pos": inputs["ph_pos"].astype(np.float32),
                "ph_dur_log": inputs["ph_dur_log"].astype(np.float32),
                "controls": inputs["controls"].astype(np.float32),
                "noise": noise,
            },
        )[0][0]

    wav = vocoder.infer(mel, inputs["f0_hz"])
    save_audio(out_wav, wav, cfg.audio.sample_rate)
    return out_wav


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize singing audio from a JSON score.")
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--onnx", type=Path, default=None)
    parser.add_argument("--meta", type=Path, default=None)
    parser.add_argument("--vocoder-dir", type=Path, default=Path("pretrained/nsf_hifigan_44.1k"))
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--solver", type=str, default="euler", choices=["euler", "midpoint"])
    parser.add_argument("--pitch-shift", type=float, default=0.0, help="Semitones offset")
    parser.add_argument("--energy-offset", type=float, default=0.0, help="dB offset")
    parser.add_argument("--breathiness-offset", type=float, default=0.0)
    parser.add_argument("--tension-offset", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--cfg-scale", type=float, default=None)
    args = parser.parse_args()

    with open(args.score, "r", encoding="utf-8") as f:
        score = json.load(f)

    out_path = synthesize_from_score(
        score=score,
        vocoder_dir=args.vocoder_dir,
        out_wav=args.out,
        ckpt_path=args.ckpt,
        onnx_path=args.onnx,
        meta_path=args.meta,
        steps=args.steps,
        solver=args.solver,
        pitch_shift=args.pitch_shift,
        energy_offset=args.energy_offset,
        breathiness_offset=args.breathiness_offset,
        tension_offset=args.tension_offset,
        seed=args.seed,
        device_str=args.device,
        cfg_scale=args.cfg_scale,
    )
    print(f"Synthesized {out_path}")


if __name__ == "__main__":
    main()
