"""Single-singer GTSinger dataset loader (word-list JSON, flat JSON, and TextGrid fallback)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from svsproto.data.opencpop import Utterance

_PHONEME_ALIASES = {
    "<SP>": "SP",
    "<AP>": "AP",
    "sil": "SP",
}


def _normalize_ph(ph: str) -> str:
    s = ph.strip()
    return _PHONEME_ALIASES.get(s, s)


def _parse_textgrid_phones(path: Path) -> tuple[list[str], list[float]]:
    """Minimal pure-Python Praat TextGrid phone tier parser (long or short format)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    tier_blocks = re.split(r"item\s*\[\d+\]\s*:", text)
    target_block = text
    for block in tier_blocks[1:]:
        m_name = re.search(r'name\s*=\s*"([^"]+)"', block)
        if m_name and m_name.group(1).lower() in {"ph", "phone", "phones", "phoneme", "phonemes"}:
            target_block = block
            break

    pattern = re.compile(
        r"xmin\s*=\s*([0-9.eE+-]+)\s+.*?xmax\s*=\s*([0-9.eE+-]+)\s+.*?text\s*=\s*\"([^\"]*)\"",
        re.DOTALL,
    )
    phonemes: list[str] = []
    durations: list[float] = []
    for xmin_s, xmax_s, label in pattern.findall(target_block):
        dur = max(0.0, float(xmax_s) - float(xmin_s))
        if dur <= 0.0:
            continue
        ph = _normalize_ph(label) if label.strip() else "SP"
        phonemes.append(ph)
        durations.append(dur)

    if not phonemes:
        raise ValueError(f"No phone intervals parsed from TextGrid: {path}")
    return phonemes, durations


def _extract_from_json(path: Path) -> list[tuple[str | None, list[str], list[float]]]:
    """Extract `(item_name, phonemes, durations)` from GTSinger JSON files.

    Supports both:
    1. Per-utterance word-list JSON (`[{"word": ..., "ph": [...], "ph_start": [...], "ph_end": [...]}, ...]`)
       from `GTSinger/GTSinger`.
    2. Flat dict/list JSON (`{"ph": [...], "ph_durs": [...]}`).
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Case 1: Real GTSinger per-utterance word-level alignment list
    if isinstance(data, list) and data and isinstance(data[0], dict) and "ph_start" in data[0]:
        phonemes: list[str] = []
        durations: list[float] = []
        prev_end: float | None = None

        for word in data:
            phs = word.get("ph", [])
            starts = word.get("ph_start", [])
            ends = word.get("ph_end", [])
            if not (len(phs) == len(starts) == len(ends)):
                raise ValueError(
                    f"{path}: mismatched ph/ph_start/ph_end lengths in word {word.get('word')!r}"
                )
            for ph_raw, s_raw, e_raw in zip(phs, starts, ends):
                s_f = float(s_raw)
                e_f = float(e_raw)
                if prev_end is not None and s_f - prev_end > 1e-3:
                    phonemes.append("SP")
                    durations.append(s_f - prev_end)
                dur = max(0.0, e_f - s_f)
                if dur > 0.0:
                    phonemes.append(_normalize_ph(str(ph_raw)))
                    durations.append(dur)
                prev_end = e_f if prev_end is None else max(prev_end, e_f)

        return [(None, phonemes, durations)] if phonemes else []

    # Case 2: Flat dict or list of flat dicts (`ph` + `ph_durs`)
    entries = data if isinstance(data, list) else [data]
    parsed: list[tuple[str | None, list[str], list[float]]] = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        phs = item.get("ph") or item.get("phonemes")
        durs = item.get("ph_durs") or item.get("ph_durations") or item.get("durations")
        if phs is None or durs is None:
            continue
        if isinstance(phs, str):
            phs = phs.strip().split()
        durs_f = [float(x) for x in durs]
        if len(phs) != len(durs_f):
            raise ValueError(f"{path}: {len(phs)} phonemes != {len(durs_f)} durations")
        name = item.get("item_name") or item.get("wav_fn")
        parsed.append((name, [_normalize_ph(str(p)) for p in phs], durs_f))
    return parsed


def load_gtsinger(
    root_dir: str | Path,
    singer: str | None = None,
    include_speech: bool = False,
) -> list[Utterance]:
    """Scan a GTSinger directory (optionally filtered by singer) for paired wav + json/TextGrid."""
    root = Path(root_dir)
    if singer:
        candidate = root / singer
        if candidate.exists():
            root = candidate

    if not root.exists():
        raise FileNotFoundError(f"GTSinger root not found: {root}")

    wav_files = sorted(root.rglob("*.wav"))
    utterances: list[Utterance] = []
    seen_ids: set[str] = set()

    for wav_path in wav_files:
        if not include_speech and "Paired_Speech_Group" in wav_path.parts:
            continue

        json_path = wav_path.with_suffix(".json")
        tg_path = wav_path.with_suffix(".TextGrid")
        rel_stem = wav_path.relative_to(root).with_suffix("").as_posix().replace("/", "_")

        if json_path.exists():
            entries = _extract_from_json(json_path)
            if len(entries) == 1:
                _, phs, durs = entries[0]
                if rel_stem not in seen_ids:
                    seen_ids.add(rel_stem)
                    utterances.append(
                        Utterance(utt_id=rel_stem, wav_path=wav_path, phonemes=phs, ph_durations=durs)
                    )
                continue

        if tg_path.exists():
            phs, durs = _parse_textgrid_phones(tg_path)
            if rel_stem not in seen_ids:
                seen_ids.add(rel_stem)
                utterances.append(
                    Utterance(utt_id=rel_stem, wav_path=wav_path, phonemes=phs, ph_durations=durs)
                )

    if not utterances:
        raise FileNotFoundError(
            f"No paired .wav + (.json or .TextGrid) utterances found under {root}"
        )
    return utterances
