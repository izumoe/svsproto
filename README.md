# svsproto

Minimal, hackable singing voice synthesis (SVS) v0 prototype focused on **explicit user-editable controls** and **fast CPU inference** via rectified flow matching + a frozen pretrained 44.1 kHz OpenVPI NSF-HiFiGAN vocoder.

## Architecture (v0)

- **Inputs**: timed phoneme sequence (`ph_ids`, `ph_pos`, `log1p(dur)`) + 5 frame-level controls:
  - `log_f0` (`log2(f0_hz / 440)`) & `uv` (voiced/unvoiced flag)
  - `energy` (frame RMS in dB)
  - `breathiness` (inter-harmonic / total energy ratio above 300 Hz)
  - `tension` (harmonic spectral tilt: `log(E[1.5–6kHz]) - log(E[80–1kHz])`)
- **Acoustic model**: lightweight ConvNeXt-1D backbone (`VelocityNet`) trained with rectified flow matching (`x_t = (1 - t) * x_0 + t * x_1`, velocity `v = x_1 - x_0`) outputting 44.1 kHz 128-bin log-mel spectrograms in 2–4 Euler/midpoint steps.
- **Vocoder**: frozen pretrained OpenVPI 44.1 kHz NSF-HiFiGAN (`nsf_hifigan_44.1k_hop512_128bin_2024.02_logE.oudep`, `sample_rate=44100`, `n_fft=2048`, `win_size=2048`, `hop_size=512`, `n_mels=128`, `fmin=40`, `fmax=16000`, `mel_base=e`, `mel_scale=slaney`).

## Quickstart

```bash
uv sync
```

### 1. Verify Vocoder Roundtrip

Downloads the official OpenVPI 44.1 kHz NSF-HiFiGAN ONNX package (if not already in `pretrained/nsf_hifigan_44.1k/`) and runs `audio -> features -> mel + f0 -> vocoder -> audio`:

```bash
uv run python scripts/roundtrip_check.py --vocoder-dir pretrained/nsf_hifigan_44.1k --out-dir outputs/roundtrip
```

You can also pass your own `.wav` files:

```bash
uv run python scripts/roundtrip_check.py --wavs path/to/vocal1.wav path/to/vocal2.wav
```

### 2. Datasets (Hugging Face) & Preprocessing

- **GTSinger (public on Hugging Face)**: `GTSinger/GTSinger` hosts multi-technique single-singer subsets (e.g. `Chinese/ZH-Alto-1`, `Chinese/ZH-Tenor-1`, `Japanese/JA-Tenor-1`, `English/EN-Alto-1`). Download a small local sample to verify before training in Colab:

```bash
python scripts/download_gtsinger.py \
  --language Chinese --singer ZH-Alto-1 --technique Breathy --song 可乐 \
  --groups Control_Group Breathy_Group --max-utts-per-group 3 \
  --out-dir data_raw/gtsinger_sample
```

- **Opencpop**: available via the official academic license form or community Hugging Face mirrors (`segments/transcriptions.txt` + `segments/wavs/`).

Preprocess into cached `.npz` features:

```bash
# Opencpop
python -m svsproto.data.preprocess \
  --dataset opencpop \
  --data-dir /path/to/opencpop \
  --out-dir data_cache/opencpop \
  --config configs/default.yaml

# Single-singer GTSinger
python -m svsproto.data.preprocess \
  --dataset gtsinger \
  --data-dir /path/to/GTSinger/Chinese \
  --singer ZH-Alto-1 \
  --out-dir data_cache/gtsinger \
  --config configs/default.yaml
```

### 3. Train

```bash
python -m svsproto.train \
  --config configs/default.yaml \
  --data-dir data_cache/opencpop \
  --out-dir runs/exp01 \
  --vocoder-dir pretrained/nsf_hifigan_44.1k
```

Resume from a checkpoint:

```bash
python -m svsproto.train \
  --config configs/default.yaml \
  --data-dir data_cache/opencpop \
  --out-dir runs/exp01 \
  --resume runs/exp01/checkpoints/latest.pt \
  --vocoder-dir pretrained/nsf_hifigan_44.1k
```

### 4. Inference from JSON Score

```bash
python -m svsproto.infer \
  --score examples/demo_score.json \
  --ckpt runs/exp01/checkpoints/best.pt \
  --vocoder-dir pretrained/nsf_hifigan_44.1k \
  --steps 4 --solver euler \
  --pitch-shift 2.0 --breathiness-offset 0.15 --tension-offset 0.5 \
  --out outputs/demo.wav
```

### 5. Export ONNX & Benchmark CPU RTF

```bash
python -m svsproto.export_onnx \
  --ckpt runs/exp01/checkpoints/best.pt \
  --out-dir exported/ \
  --steps 4 --solver euler \
  --vocoder-dir pretrained/nsf_hifigan_44.1k
```

## Colab Training

Open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Google Colab (L4 or A100 runtime). It mounts Google Drive, installs dependencies, runs the vocoder roundtrip check, caches features, trains with Drive checkpointing, renders 2/4/8-step & slider-sweep demos, and exports ONNX.

## Tests

```bash
uv run pytest -v
```
