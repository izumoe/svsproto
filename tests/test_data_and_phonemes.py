"""Unit tests for dataset loaders, phoneme rasterization, and batch collation."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from svsproto.config import Config
from svsproto.data.dataset import (
    CachedSVSDataset,
    FeatureStats,
    collate_svs_batch,
    create_synthetic_cached_dataset,
)
from svsproto.data.gtsinger import load_gtsinger
from svsproto.data.opencpop import load_opencpop
from svsproto.data.phonemes import PhonemeVocab, rasterize_phonemes


def test_opencpop_and_gtsinger_loaders(tmp_path: Path) -> None:
    # Opencpop fixture
    oc_root = tmp_path / "opencpop"
    (oc_root / "segments" / "wavs").mkdir(parents=True)
    wav = np.zeros(44100, dtype=np.float32)
    sf.write(oc_root / "segments" / "wavs" / "200101.wav", wav, 44100)
    (oc_root / "segments" / "transcriptions.txt").write_text(
        "200101|你好|n i3 h ao3|C4 C4 D4 D4|0.25 0.25 0.25 0.25|0.15 0.35 0.15 0.35|0 0 0 0\n",
        encoding="utf-8",
    )
    oc_utts = load_opencpop(oc_root)
    assert len(oc_utts) == 1
    assert oc_utts[0].phonemes == ["n", "i3", "h", "ao3"]
    assert oc_utts[0].ph_durations == [0.15, 0.35, 0.15, 0.35]

    # GTSinger JSON + TextGrid fixture
    gt_root = tmp_path / "gtsinger" / "ZH-Alto-1"
    gt_root.mkdir(parents=True)
    sf.write(gt_root / "song1.wav", wav, 44100)
    (gt_root / "song1.json").write_text(
        json.dumps({"ph": ["SP", "a", "AP"], "ph_durs": [0.2, 0.6, 0.2]}),
        encoding="utf-8",
    )
    sf.write(gt_root / "song2.wav", wav, 44100)
    (gt_root / "song2.TextGrid").write_text(
        'File type = "ooTextFile"\nObject class = "TextGrid"\n'
        'item [1]:\n  name = "ph"\n'
        '  intervals [1]:\n    xmin = 0.0\n    xmax = 0.5\n    text = "l"\n'
        '  intervals [2]:\n    xmin = 0.5\n    xmax = 1.0\n    text = "a"\n',
        encoding="utf-8",
    )
    # Real GTSinger word-list JSON format + Paired_Speech_Group exclusion
    word_dir = gt_root / "Breathy" / "SongA" / "Control_Group"
    word_dir.mkdir(parents=True)
    sf.write(word_dir / "0000.wav", wav, 44100)
    (word_dir / "0000.json").write_text(
        json.dumps([
            {"word": "<SP>", "ph": ["<SP>"], "ph_start": [0.0], "ph_end": [0.1]},
            {"word": "可", "ph": ["k", "e"], "ph_start": [0.15, 0.25], "ph_end": [0.25, 0.5]},
        ]),
        encoding="utf-8",
    )
    speech_dir = gt_root / "Breathy" / "SongA" / "Paired_Speech_Group"
    speech_dir.mkdir(parents=True)
    sf.write(speech_dir / "0000.wav", wav, 44100)
    (speech_dir / "0000.json").write_text(
        json.dumps([{"word": "可", "ph": ["k", "e"], "ph_start": [0.0, 0.1], "ph_end": [0.1, 0.3]}]),
        encoding="utf-8",
    )

    gt_utts = load_gtsinger(tmp_path / "gtsinger", singer="ZH-Alto-1")
    by_id = {u.utt_id: u for u in gt_utts}
    assert len(by_id) == 3
    assert by_id["song1"].phonemes == ["SP", "a", "AP"]
    assert by_id["song2"].phonemes == ["l", "a"]
    # Inserted SP gap between 0.1 and 0.15
    assert by_id["Breathy_SongA_Control_Group_0000"].phonemes == ["SP", "SP", "k", "e"]
    assert np.allclose(by_id["Breathy_SongA_Control_Group_0000"].ph_durations, [0.1, 0.05, 0.1, 0.25])


def test_rasterize_phonemes_and_collate(tmp_path: Path) -> None:
    vocab = PhonemeVocab.build_from_utterances([["l", "a", "s", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10"]])
    n_frames = 86
    rast = rasterize_phonemes(["SP", "l", "a", "AP"], [0.1, 0.15, 0.6, 0.15], n_frames, 44100, 512, vocab)
    assert rast["ph_ids"].shape == (n_frames,)
    assert rast["ph_pos"].shape == (n_frames,)
    assert rast["ph_dur_log"].shape == (n_frames,)
    assert float(np.min(rast["ph_pos"])) >= 0.0
    assert float(np.max(rast["ph_pos"])) <= 1.0

    # Regression: total_dur differing from n_frames * hop_size / sr by > 10ms must scale proportionally
    phs_10 = [f"p{i}" for i in range(1, 11)]
    durs_10 = [0.105] * 10  # 1.05s vs 1.00s (86 frames)
    rast_10 = rasterize_phonemes(phs_10, durs_10, n_frames, 44100, 512, vocab)
    counts = {vocab.encode(p): int(np.sum(rast_10["ph_ids"] == vocab.encode(p))) for p in phs_10}
    assert all(7 <= c <= 10 for c in counts.values()), f"Unexpected frame counts: {counts}"

    cfg = Config()
    cache_dir = create_synthetic_cached_dataset(tmp_path / "cache", cfg, n_train=3, n_val=1)
    stats = FeatureStats.load(cache_dir / "stats.json")
    assert np.all(np.isfinite(stats.ctrl_mean)) and np.all(stats.ctrl_std > 0.0)
    assert stats.ctrl_mean[1] == 0.0 and stats.ctrl_std[1] == 1.0
    # Unvoiced frames (uv=0, breathiness=0.0 dB) must not inject +14sigma spikes
    test_ctrl = np.array([[0.0, 0.0], [0.0, 1.0], [-20.0, -20.0], [0.0, -15.0], [-100.0, 100.0]], dtype=np.float32)
    norm_ctrl = stats.normalize_controls(test_ctrl)
    assert norm_ctrl[3, 0] == 0.0
    for idx in (0, 2, 3, 4):
        assert float(np.min(norm_ctrl[idx])) >= -5.0 and float(np.max(norm_ctrl[idx])) <= 5.0
    ds = CachedSVSDataset(cache_dir, split="train", max_frames=64)
    ds_ram = CachedSVSDataset(cache_dir, split="train", max_frames=64, cache_in_ram=True)
    assert ds_ram[0]["mel"].shape == ds[0]["mel"].shape
    assert ds_ram[0]["controls"].shape == ds[0]["controls"].shape
    items = [ds[0], ds[1]]
    batch = collate_svs_batch(items)
    assert batch["mel"].shape[0] == 2
    assert batch["mel"].shape[1] == cfg.audio.n_mels
    assert batch["controls"].shape[1] == 5
    assert batch["mask"].dtype == batch["mask"].bool().dtype
    assert int(batch["mask"][0].sum().item()) == int(batch["lengths"][0].item())
