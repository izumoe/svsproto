"""Unit tests for rectified flow acoustic model, loss convergence, and sampling."""

import onnxruntime as ort
import torch

from svsproto.config import ModelConfig
from svsproto.model.flow_matching import ONNXAcousticFlowWrapper, RectifiedFlowAcousticModel


def test_flow_model_loss_decreases_and_samples() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(cond_dim=64, hidden_dim=64, cond_layers=1, num_layers=3, cond_drop_prob=0.0)
    model = RectifiedFlowAcousticModel(vocab_size=16, n_mels=128, cfg=cfg)

    bsz, t_len = 2, 48
    mel = torch.randn(bsz, 128, t_len)
    ph_ids = torch.randint(0, 16, (bsz, t_len))
    ph_pos = torch.linspace(0.0, 1.0, t_len).unsqueeze(0).expand(bsz, -1)
    ph_dur_log = torch.full((bsz, t_len), 0.3)
    controls = torch.randn(bsz, 5, t_len)
    mask = torch.ones(bsz, t_len, dtype=torch.bool)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    model.train()
    for _ in range(15):
        opt.zero_grad()
        loss, _ = model.compute_loss(mel, ph_ids, ph_pos, ph_dur_log, controls, mask)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0]

    model.eval()
    for solver in ("euler", "midpoint"):
        for steps in (2, 4, 8):
            out = model.sample(ph_ids, ph_pos, ph_dur_log, controls, steps=steps, solver=solver)
            assert out.shape == (bsz, 128, t_len)
            assert torch.all(torch.isfinite(out))


def test_dilated_flow_with_recon_and_freq_weights() -> None:
    torch.manual_seed(1)
    cfg = ModelConfig(
        cond_dim=64,
        hidden_dim=64,
        cond_layers=1,
        num_layers=6,
        dilations=[1, 2, 4],
        mel_recon_weight=0.25,
        high_freq_weight=1.5,
    )
    model = RectifiedFlowAcousticModel(vocab_size=16, n_mels=128, cfg=cfg)
    bsz, t_len = 2, 48
    mel = torch.randn(bsz, 128, t_len)
    ph_ids = torch.randint(0, 16, (bsz, t_len))
    ph_pos = torch.linspace(0.0, 1.0, t_len).unsqueeze(0).expand(bsz, -1)
    ph_dur_log = torch.full((bsz, t_len), 0.3)
    controls = torch.randn(bsz, 5, t_len)
    mask = torch.ones(bsz, t_len, dtype=torch.bool)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    model.train()
    for _ in range(15):
        opt.zero_grad()
        loss, info = model.compute_loss(mel, ph_ids, ph_pos, ph_dur_log, controls, mask)
        assert "recon" in info and torch.isfinite(loss)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0]


def test_mse_flow_and_cfg_sampling() -> None:
    torch.manual_seed(2)
    cfg = ModelConfig(
        cond_dim=64,
        hidden_dim=64,
        cond_layers=1,
        num_layers=3,
        cond_drop_prob=0.1,
        cfg_scale=1.5,
        flow_loss_type="mse",
    )
    model = RectifiedFlowAcousticModel(vocab_size=16, n_mels=128, cfg=cfg)
    bsz, t_len = 2, 48
    mel = torch.randn(bsz, 128, t_len)
    ph_ids = torch.randint(0, 16, (bsz, t_len))
    ph_pos = torch.linspace(0.0, 1.0, t_len).unsqueeze(0).expand(bsz, -1)
    ph_dur_log = torch.full((bsz, t_len), 0.3)
    controls = torch.randn(bsz, 5, t_len)
    mask = torch.ones(bsz, t_len, dtype=torch.bool)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    model.train()
    for _ in range(15):
        opt.zero_grad()
        loss, _ = model.compute_loss(mel, ph_ids, ph_pos, ph_dur_log, controls, mask)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0]

    model.eval()
    noise = torch.randn(bsz, 128, t_len)
    for solver in ("euler", "midpoint"):
        out_cfg = model.sample(ph_ids, ph_pos, ph_dur_log, controls, steps=4, solver=solver, noise=noise, cfg_scale=1.5)
        out_nocfg = model.sample(ph_ids, ph_pos, ph_dur_log, controls, steps=4, solver=solver, noise=noise, cfg_scale=1.0)
        assert out_cfg.shape == (bsz, 128, t_len) and torch.all(torch.isfinite(out_cfg))
        assert out_nocfg.shape == (bsz, 128, t_len) and torch.all(torch.isfinite(out_nocfg))
        assert float(torch.max(torch.abs(out_cfg - out_nocfg))) > 1e-4

    mel_mean = torch.zeros(128)
    mel_std = torch.ones(128)
    wrapper = ONNXAcousticFlowWrapper(model, mel_mean, mel_std, steps=4, solver="euler", cfg_scale=1.5).eval()
    with torch.no_grad():
        wrap_out = wrapper(ph_ids, ph_pos, ph_dur_log, controls, noise)
        ref_out = model.sample(ph_ids, ph_pos, ph_dur_log, controls, steps=4, solver="euler", noise=noise, cfg_scale=1.5)
        assert float(torch.max(torch.abs(wrap_out - ref_out))) < 1e-5


def test_dit_backbone_train_cfg_and_onnx_export(tmp_path) -> None:
    torch.manual_seed(3)
    cfg = ModelConfig(
        backbone="dit",
        cond_dim=64,
        hidden_dim=64,
        cond_layers=1,
        num_layers=2,
        num_heads=4,
        mlp_ratio=2.5,
        use_2d_stem=True,
        cond_drop_prob=0.1,
        cfg_scale=1.5,
        flow_loss_type="mse",
    )
    model = RectifiedFlowAcousticModel(vocab_size=16, n_mels=128, cfg=cfg)
    bsz, t_len = 2, 48
    mel = torch.randn(bsz, 128, t_len)
    ph_ids = torch.randint(0, 16, (bsz, t_len))
    ph_pos = torch.linspace(0.0, 1.0, t_len).unsqueeze(0).expand(bsz, -1)
    ph_dur_log = torch.full((bsz, t_len), 0.3)
    controls = torch.randn(bsz, 5, t_len)
    mask = torch.ones(bsz, t_len, dtype=torch.bool)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    model.train()
    for _ in range(12):
        opt.zero_grad()
        loss, _ = model.compute_loss(mel, ph_ids, ph_pos, ph_dur_log, controls, mask)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0]

    model.eval()
    wrapper = ONNXAcousticFlowWrapper(
        model=model,
        mel_mean=torch.zeros(128),
        mel_std=torch.ones(128),
        steps=4,
        solver="euler",
        cfg_scale=1.5,
    ).eval()

    onnx_path = tmp_path / "dit.onnx"
    noise = torch.randn(1, 128, t_len)
    torch.onnx.export(
        wrapper,
        (ph_ids[:1], ph_pos[:1], ph_dur_log[:1], controls[:1], noise),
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

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for t_test in (48, 73):
        t_ph_ids = torch.randint(0, 16, (1, t_test))
        t_ph_pos = torch.linspace(0.0, 1.0, t_test).unsqueeze(0)
        t_ph_dur = torch.full((1, t_test), 0.3)
        t_ctrl = torch.randn(1, 5, t_test)
        t_noise = torch.randn(1, 128, t_test)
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
        assert float((pt_out - ort_out).__abs__().max()) < 1e-4
