"""Phoneme vocabulary and frame-level rasterization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

SPECIAL_TOKENS = ("<PAD>", "<UNK>", "SP", "AP")


class PhonemeVocab:
    """Bidirectional mapping between phoneme strings and integer IDs."""

    def __init__(self, tokens: list[str] | None = None) -> None:
        if tokens is None:
            tokens = list(SPECIAL_TOKENS)
        self.id_to_token: list[str] = list(tokens)
        self.token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(self.id_to_token)}
        self.pad_id = self.token_to_id.get("<PAD>", 0)
        self.unk_id = self.token_to_id.get("<UNK>", 1)

    def __len__(self) -> int:
        return len(self.id_to_token)

    def encode(self, ph: str) -> int:
        return self.token_to_id.get(ph, self.unk_id)

    def encode_seq(self, phonemes: Iterable[str]) -> list[int]:
        return [self.encode(p) for p in phonemes]

    @classmethod
    def build_from_utterances(cls, phoneme_lists: Iterable[Iterable[str]]) -> PhonemeVocab:
        tokens = list(SPECIAL_TOKENS)
        seen = set(tokens)
        extras: set[str] = set()
        for seq in phoneme_lists:
            for ph in seq:
                if ph not in seen:
                    extras.add(ph)
        tokens.extend(sorted(extras))
        return cls(tokens)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"tokens": self.id_to_token}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> PhonemeVocab:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["tokens"])


def rasterize_phonemes(
    phonemes: list[str],
    durations_sec: list[float],
    n_frames: int,
    sr: int,
    hop_size: int,
    vocab: PhonemeVocab,
) -> dict[str, np.ndarray]:
    """Rasterize timed phonemes onto an exact-length `[n_frames]` frame grid.

    Uses cumulative time boundaries so frame counts always sum cleanly to `n_frames`.
    """
    if len(phonemes) != len(durations_sec):
        raise ValueError(
            f"Phoneme count ({len(phonemes)}) != duration count ({len(durations_sec)})"
        )
    if n_frames <= 0:
        raise ValueError(f"n_frames must be positive, got {n_frames}")

    ph_ids = np.full(n_frames, vocab.pad_id, dtype=np.int64)
    ph_pos = np.zeros(n_frames, dtype=np.float32)
    ph_dur_log = np.zeros(n_frames, dtype=np.float32)

    if not phonemes:
        return {"ph_ids": ph_ids, "ph_pos": ph_pos, "ph_dur_log": ph_dur_log}

    durs = np.asarray(durations_sec, dtype=np.float64)
    durs = np.maximum(durs, 0.0)
    total_dur = float(np.sum(durs))
    if total_dur <= 0.0:
        durs = np.ones(len(phonemes), dtype=np.float64)
        total_dur = float(len(phonemes))

    # Map cumulative seconds [0, total_dur] directly onto frame indices [0, n_frames]
    scale = float(n_frames) / total_dur
    cum_frames = np.round(np.cumsum(durs) * scale).astype(np.int64)
    cum_frames = np.clip(cum_frames, 0, n_frames)
    cum_frames[-1] = n_frames

    prev = 0
    for i, (ph, dur) in enumerate(zip(phonemes, durs)):
        end = int(cum_frames[i])
        if end <= prev:
            continue
        pid = vocab.encode(ph)
        count = end - prev
        ph_ids[prev:end] = pid
        if count == 1:
            ph_pos[prev] = 0.5
        else:
            ph_pos[prev:end] = np.linspace(0.0, 1.0, count, dtype=np.float32)
        ph_dur_log[prev:end] = np.float32(np.log1p(dur))
        prev = end

    # Fill any trailing unassigned frames with last phoneme
    if prev < n_frames:
        ph_ids[prev:] = vocab.encode(phonemes[-1])
        ph_pos[prev:] = 1.0
        ph_dur_log[prev:] = np.float32(np.log1p(durs[-1]))

    return {"ph_ids": ph_ids, "ph_pos": ph_pos, "ph_dur_log": ph_dur_log}
