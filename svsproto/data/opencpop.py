"""Opencpop dataset loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Utterance:
    utt_id: str
    wav_path: Path
    phonemes: list[str]
    ph_durations: list[float]
    notes: list[str] | None = None
    note_durations: list[float] | None = None
    slurs: list[int] | None = None


def load_opencpop(
    root_dir: str | Path,
    split_file: str = "segments/transcriptions.txt",
) -> list[Utterance]:
    """Load Opencpop 7-column pipe-delimited manifest.

    Format: `utt_id|text|phonemes|notes|note_durations|ph_durations|slurs`
    """
    root = Path(root_dir)
    manifest = root / split_file
    if not manifest.exists():
        # Also allow transcriptions.txt directly at root
        alt = root / "transcriptions.txt"
        if alt.exists():
            manifest = alt
        else:
            raise FileNotFoundError(f"Opencpop split file not found: {manifest}")

    wav_dir = root / "segments" / "wavs"
    if not wav_dir.exists():
        wav_dir = root / "wavs"

    utterances: list[Utterance] = []
    with open(manifest, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split("|")
            if len(parts) < 6:
                raise ValueError(
                    f"{manifest}:{line_no}: expected >=6 pipe-delimited columns, got {len(parts)}"
                )
            utt_id = parts[0].strip()
            phonemes = parts[2].strip().split()
            notes = parts[3].strip().split() if parts[3].strip() else None
            note_durs = [float(x) for x in parts[4].strip().split()] if parts[4].strip() else None
            ph_durs = [float(x) for x in parts[5].strip().split()]
            slurs = [int(x) for x in parts[6].strip().split()] if len(parts) >= 7 and parts[6].strip() else None

            if len(phonemes) != len(ph_durs):
                raise ValueError(
                    f"{manifest}:{line_no} ({utt_id}): {len(phonemes)} phonemes != {len(ph_durs)} durations"
                )

            wav_name = utt_id if utt_id.endswith(".wav") else f"{utt_id}.wav"
            wav_path = wav_dir / wav_name
            if not wav_path.exists():
                raise FileNotFoundError(f"Missing wav file for {utt_id}: {wav_path}")

            utterances.append(
                Utterance(
                    utt_id=Path(wav_name).stem,
                    wav_path=wav_path,
                    phonemes=phonemes,
                    ph_durations=ph_durs,
                    notes=notes,
                    note_durations=note_durs,
                    slurs=slurs,
                )
            )
    return utterances
