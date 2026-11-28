"""End-to-end smoke test: train -> export ONNX (parity + RTF) -> infer PyTorch & ONNX."""

import json
from pathlib import Path

import pytest

from svsproto.config import Config
from svsproto.data.dataset import create_synthetic_cached_dataset
from svsproto.export_onnx import export_and_benchmark
from svsproto.infer import synthesize_from_score
from svsproto.train import train

VOCODER_DIR = Path("pretrained/nsf_hifigan_44.1k")


@pytest.mark.skipif(
    not (VOCODER_DIR / "vocoder.yaml").exists(),
    reason="Pretrained 44.1kHz NSF-HiFiGAN vocoder not present",
)
def test_end_to_end_train_export_infer(tmp_path: Path) -> None:
    cfg = Config()
    cfg.model.cond_dim = 64
    cfg.model.hidden_dim = 64
    cfg.model.cond_layers = 1
    cfg.model.num_layers = 2
    cfg.train.batch_size = 2
    cfg.train.max_frames = 64
    cfg.train.warmup_steps = 2
    cfg.train.total_steps = 6
    cfg.train.val_every = 6
    cfg.train.save_every = 6
    cfg.train.log_every = 3
    cfg.train.num_workers = 0
    cfg.train.amp = False

    data_dir = create_synthetic_cached_dataset(tmp_path / "cache", cfg, n_train=4, n_val=1)
    run_dir = tmp_path / "run"
    ckpt_path = train(
        cfg=cfg,
        data_dir=data_dir,
        out_dir=run_dir,
        vocoder_dir=VOCODER_DIR,
        device_str="cpu",
    )
    assert ckpt_path.exists()
    metrics_file = run_dir / "metrics.jsonl"
    assert metrics_file.exists()
    metric_rows = [json.loads(line) for line in metrics_file.read_text(encoding="utf-8").splitlines()]
    assert any(r["type"] == "train" for r in metric_rows)
    assert any(r["type"] == "val" for r in metric_rows)

    export_dir = tmp_path / "exported"
    res = export_and_benchmark(
        ckpt_path=ckpt_path,
        out_dir=export_dir,
        steps=4,
        solver="euler",
        vocoder_dir=VOCODER_DIR,
        benchmark_sec=1.0,
        iters=2,
    )
    assert Path(res["onnx_path"]).exists()
    assert res["max_abs_diff"] < 1e-3

    score = json.loads(Path("examples/demo_score.json").read_text(encoding="utf-8"))
    pt_wav = tmp_path / "out_pt.wav"
    onnx_wav = tmp_path / "out_onnx.wav"

    synthesize_from_score(
        score=score,
        vocoder_dir=VOCODER_DIR,
        out_wav=pt_wav,
        ckpt_path=ckpt_path,
        steps=4,
        pitch_shift=2.0,
    )
    synthesize_from_score(
        score=score,
        vocoder_dir=VOCODER_DIR,
        out_wav=onnx_wav,
        onnx_path=Path(res["onnx_path"]),
        breathiness_offset=0.2,
    )
    assert pt_wav.exists() and pt_wav.stat().st_size > 1000
    assert onnx_wav.exists() and onnx_wav.stat().st_size > 1000
