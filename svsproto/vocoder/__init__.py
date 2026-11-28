"""Pretrained 44.1kHz NSF-HiFiGAN ONNX vocoder wrapper."""

from svsproto.vocoder.nsf_hifigan import NsfHifiGanVocoder, download_openvpi_vocoder

__all__ = ["NsfHifiGanVocoder", "download_openvpi_vocoder"]
