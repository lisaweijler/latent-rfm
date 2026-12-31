"""MAE-style RGB decoder (ViT decoder on 4-level backbone tokens) and its GAN training pieces.

Adapted from the stage-1 decoder and discriminator of GLD (MIT License, Copyright (c) 2025
Boyang Zheng); the decoder there is the Hugging Face ViTMAE decoder (Apache License 2.0,
Copyright 2022 Facebook AI and The HuggingFace Inc. team). Differences: per-level input
LayerNorm, SDPA attention, no `transformers` dependency.
"""
from .decoder import MAEDecoder, MAEDecoderConfig, VGGTMAERGBHead, load_mae_rgb_head

__all__ = ["MAEDecoder", "MAEDecoderConfig", "VGGTMAERGBHead", "load_mae_rgb_head"]
