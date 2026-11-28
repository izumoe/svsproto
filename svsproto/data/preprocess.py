"""Dataset preprocessing CLI: extract features, rasterize phonemes, compute stats."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from svsproto.config import Config, load_config
from svsproto.data.dataset import StatsAccumulator
from svsproto.data.gtsinger import load_gtsinger
from svsproto.data.opencpop import Utterance, load_opencpop
from svsproto.data.phonemes import PhonemeVocab, rasterize_phonemes
from svsproto.features.extract import extract_all
from svsproto.features.mel import load_audio


def preprocess_utterances(
    utterances: list[Utterance],
    out_dir: str | Path,
    cfg: Config,
    val_ratio: float = 0.05,
    f0_backend: str | None = None,
    device: str = "cpu",
    seed: int = 42,
) -> Path:
    """Extract features, build vocab and stats, and save cached `.npz` + manifests."""
    out = Path(out_dir)
    feat_dir = out / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    vocab = PhonemeVocab.build_from_utterances(u.phonemes for u in utterances)
    vocab.save(out / "vocab.json")

    stats_acc = StatsAccumulator(cfg.audio.n_mels)

    records: list[dict[str, Any]] = []
    for utt in tqdm(utterances, desc="Preprocessing"):
        audio = load_audio(utt.wav_path, sr=cfg.audio.sample_rate)
        bundle = extract_all(audio, cfg, f0_backend=f0_backend, device=device)
        rast = rasterize_phonemes(
            phonemes=utt.phonemes,
            durations_sec=utt.ph_durations,
            n_frames=bundle.n_frames,
            sr=cfg.audio.sample_rate,
            hop_size=cfg.audio.hop_size,
            vocab=vocab,
        )

        rel_path = f"features/{utt.utt_id}.npz"
        np.savez(
            out / rel_path,
            mel=bundle.mel,
            f0_hz=bundle.f0_hz,
            log_f0=bundle.log_f0,
            uv=bundle.uv,
            energy=bundle.energy,
            breathiness=bundle.breathiness,
            tension=bundle.tension,
            ph_ids=rast["ph_ids"],
            ph_pos=rast["ph_pos"],
            ph_dur_log=rast["ph_dur_log"],
        )

        stats_acc.update(bundle.mel, bundle.controls_matrix(), bundle.uv)

        records.append({"utt_id": utt.utt_id, "path": rel_path, "n_frames": bundle.n_frames})

    stats = stats_acc.finalize()
    stats.save(out / "stats.json")

    rng = np.random.default_rng(seed)
    indices = np.arange(len(records))
    rng.shuffle(indices)
    n_val = max(1, int(round(len(records) * val_ratio))) if len(records) > 1 else 0
    val_idx = set(indices[:n_val].tolist())
    val_records = [r for i, r in enumerate(records) if i in val_idx]
    train_records = [r for i, r in enumerate(records) if i not in val_idx]
    if not train_records:
        train_records = val_records

    with open(out / "train.json", "w", encoding="utf-8") as f:
        json.dump(train_records, f, indent=2)
    with open(out / "val.json", "w", encoding="utf-8") as f:
        json.dump(val_records, f, indent=2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess Opencpop or GTSinger dataset.")
    parser.add_argument("--dataset", required=True, choices=["opencpop", "gtsinger"])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--split-file", type=str, default="segments/transcriptions.txt")
    parser.add_argument("--singer", type=str, default=None, help="Optional singer subfolder for GTSinger")
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--f0-backend", type=str, default=None, choices=["auto", "fcpe", "pyin"])
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--limit", type=int, default=0, help="Optional utterance cap for quick tests")
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config.exists() else Config()
    if args.dataset == "opencpop":
        utterances = load_opencpop(args.data_dir, split_file=args.split_file)
    else:
        utterances = load_gtsinger(args.data_dir, singer=args.singer)

    if args.limit > 0:
        utterances = utterances[: args.limit]

    out = preprocess_utterances(
        utterances=utterances,
        out_dir=args.out_dir,
        cfg=cfg,
        val_ratio=args.val_ratio,
        f0_backend=args.f0_backend,
        device=args.device,
    )
    print(f"Preprocessed {len(utterances)} utterances into {out}")


if __name__ == "__main__":
    main()
