"""MAE-style ViT decoder for RGB reconstruction from 4-level VGGT tokens (App. B.1).

Adapted from GLD's stage-1 decoder (MIT License, Copyright (c) 2025 Boyang Zheng), itself the
Hugging Face ViTMAE decoder (Apache License 2.0, Copyright 2022 Facebook AI and The HuggingFace
Inc. team):
pre-LN ViT blocks with GELU MLPs, a CLS token, a frozen 2D sin-cos position embedding on a
square base grid (bicubic-interpolated to the target grid), patch-14 unpatchify, output in
ImageNet-normalized RGB space. As in VGGT's DPT heads, one shared LayerNorm is applied to
each of the four 2048-d level slices before the input projection.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class MAEDecoderConfig:
    input_dim: int = 8192          # 4 levels x 2048 (VGGT-1B blocks [4, 11, 17, 23])
    num_levels: int = 4
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    mlp_dim: int = 3072
    patch_size: int = 14
    num_channels: int = 3
    base_image_size: int = 504     # square base grid for the sin-cos pos-embed
    layer_norm_eps: float = 1e-6
    qkv_bias: bool = True
    dropout: float = 0.0
    attention_dropout: float = 0.0

    @property
    def level_dim(self) -> int:
        return self.input_dim // self.num_levels

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# 2D sin-cos positional embedding (MAE)
# ---------------------------------------------------------------------------
def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_2d_sincos_pos_embed(embed_dim, grid_size):
    """(1 + grid_size**2, embed_dim); the first row (CLS token) is zero."""
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # w goes first (MAE convention)
    grid = np.stack(grid, axis=0).reshape([2, 1, grid_size, grid_size])
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    pos_embed = np.concatenate([emb_h, emb_w], axis=1)
    return np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)


# ---------------------------------------------------------------------------
# ViT block (parameter names mirror HF ViTMAELayer)
# ---------------------------------------------------------------------------
class _SelfAttention(nn.Module):
    def __init__(self, cfg: MAEDecoderConfig):
        super().__init__()
        if cfg.hidden_size % cfg.num_heads != 0:
            raise ValueError(f"hidden_size {cfg.hidden_size} not divisible by num_heads {cfg.num_heads}")
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.hidden_size // cfg.num_heads
        self.query = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=cfg.qkv_bias)
        self.key = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=cfg.qkv_bias)
        self.value = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=cfg.qkv_bias)
        self.attention_dropout = cfg.attention_dropout

    def forward(self, x):
        B, L, D = x.shape
        q = self.query(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attention_dropout if self.training else 0.0
        )
        return out.transpose(1, 2).reshape(B, L, D)


class _SelfOutput(nn.Module):
    def __init__(self, cfg: MAEDecoderConfig):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.dense(x))


class _Attention(nn.Module):
    def __init__(self, cfg: MAEDecoderConfig):
        super().__init__()
        self.attention = _SelfAttention(cfg)
        self.output = _SelfOutput(cfg)

    def forward(self, x):
        return self.output(self.attention(x))


class _Intermediate(nn.Module):
    def __init__(self, cfg: MAEDecoderConfig):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_size, cfg.mlp_dim)

    def forward(self, x):
        return F.gelu(self.dense(x))


class _Output(nn.Module):
    def __init__(self, cfg: MAEDecoderConfig):
        super().__init__()
        self.dense = nn.Linear(cfg.mlp_dim, cfg.hidden_size)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, residual):
        return self.dropout(self.dense(x)) + residual


class ViTLayer(nn.Module):
    def __init__(self, cfg: MAEDecoderConfig):
        super().__init__()
        self.attention = _Attention(cfg)
        self.intermediate = _Intermediate(cfg)
        self.output = _Output(cfg)
        self.layernorm_before = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.layernorm_after = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)

    def forward(self, x):
        x = self.attention(self.layernorm_before(x)) + x
        return self.output(self.intermediate(self.layernorm_after(x)), x)


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------
class MAEDecoder(nn.Module):
    """Tokens (B, N, input_dim) -> patchified pixels (B, N, p*p*3), for any patch grid."""

    def __init__(self, cfg: MAEDecoderConfig):
        super().__init__()
        self.cfg = cfg
        p = cfg.patch_size
        if cfg.base_image_size % p != 0:
            raise ValueError(f"base_image_size {cfg.base_image_size} must be divisible by patch_size {p}")
        if cfg.input_dim % cfg.num_levels != 0:
            raise ValueError(f"input_dim {cfg.input_dim} must be divisible by num_levels {cfg.num_levels}")

        # One LayerNorm shared across the four levels, like VGGT's DPTHead.norm.
        self.input_norm = nn.LayerNorm(cfg.level_dim)

        self.decoder_embed = nn.Linear(cfg.input_dim, cfg.hidden_size, bias=True)
        self.base_grid = cfg.base_image_size // p
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, self.base_grid * self.base_grid + 1, cfg.hidden_size), requires_grad=False
        )
        self.trainable_cls_token = nn.Parameter(torch.zeros(1, 1, cfg.hidden_size))
        self.decoder_layers = nn.ModuleList([ViTLayer(cfg) for _ in range(cfg.num_layers)])
        self.decoder_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.decoder_pred = nn.Linear(cfg.hidden_size, p * p * cfg.num_channels, bias=True)
        self._init_weights()

    def _init_weights(self):
        pe = get_2d_sincos_pos_embed(self.cfg.hidden_size, self.base_grid)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(pe).float().unsqueeze(0))
        # HF ViTMAE init: trunc-normal(0.02) linears, zero biases, unit LN.
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    # -- helpers ------------------------------------------------------------
    def interpolate_pos_encoding(self, grid_hw: Tuple[int, int]) -> torch.Tensor:
        hp, wp = grid_hw
        g = self.base_grid
        cls_pos = self.decoder_pos_embed[:, :1]
        patch_pos = self.decoder_pos_embed[:, 1:]
        if (hp, wp) == (g, g):
            return self.decoder_pos_embed
        dim = patch_pos.shape[-1]
        patch_pos = patch_pos.reshape(1, g, g, dim).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos.float(), size=(hp, wp), mode="bicubic", align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, hp * wp, dim)
        return torch.cat([cls_pos, patch_pos.to(cls_pos.dtype)], dim=1)

    def unpatchify(self, x: torch.Tensor, image_hw: Tuple[int, int]) -> torch.Tensor:
        p, c = self.cfg.patch_size, self.cfg.num_channels
        H, W = image_hw
        hp, wp = H // p, W // p
        B = x.shape[0]
        x = x.reshape(B, hp, wp, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(B, c, hp * p, wp * p)

    # -- forward ------------------------------------------------------------
    def forward(self, tokens: torch.Tensor, image_hw: Tuple[int, int]) -> torch.Tensor:
        """tokens: (B, N, input_dim) patch tokens (no camera / register tokens).

        Returns patchified pixels (B, N, p*p*3) in ImageNet-normalized RGB space.
        """
        H, W = image_hw
        p = self.cfg.patch_size
        if H % p or W % p:
            raise ValueError(f"image size {image_hw} must be divisible by patch_size {p}")
        hp, wp = H // p, W // p
        if tokens.shape[1] != hp * wp:
            raise ValueError(f"got N={tokens.shape[1]} tokens, expected {hp}x{wp}={hp*wp} for image {image_hw}")

        B, N, D = tokens.shape
        tokens = self.input_norm(tokens.reshape(B, N, self.cfg.num_levels, self.cfg.level_dim)).reshape(B, N, D)

        x = self.decoder_embed(tokens)
        cls = self.trainable_cls_token.expand(x.shape[0], -1, -1).to(x.dtype)
        x = torch.cat([cls, x], dim=1)
        x = x + self.interpolate_pos_encoding((hp, wp)).to(x.dtype)

        for layer in self.decoder_layers:
            x = layer(x)

        x = self.decoder_norm(x)
        return self.decoder_pred(x)[:, 1:]

    def decode_images(self, tokens: torch.Tensor, image_hw: Tuple[int, int]) -> torch.Tensor:
        """tokens (B, N, input_dim) -> RGB (B, 3, H, W) in [0, 1] space (unclamped)."""
        logits = self.forward(tokens, image_hw)
        rgb = self.unpatchify(logits, image_hw)
        mean = torch.tensor(IMAGENET_MEAN, device=rgb.device, dtype=rgb.dtype).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=rgb.device, dtype=rgb.dtype).view(1, 3, 1, 1)
        return rgb * std + mean


class VGGTMAERGBHead(nn.Module):
    """RGB decoder on the concatenated multi-level VGGT patch tokens.

    forward(tokens (B, S, P, 8192), images (B, S, 3, H, W)) -> (rgb, conf):
    rgb (B, S, H, W, 3) in [0, 1] space, unclamped; conf (B, S, H, W) is all zeros.
    ``images`` is used for H and W only. If the tokens still carry ``patch_start_idx``
    leading special tokens, these are stripped.
    """

    def __init__(self, cfg: MAEDecoderConfig):
        super().__init__()
        self.cfg = cfg
        self.decoder = MAEDecoder(cfg)

    @property
    def last_layer(self) -> nn.Parameter:
        return self.decoder.decoder_pred.weight

    def forward(self, tokens, images, patch_start_idx=0):
        B, S, P, D = tokens.shape
        H, W = images.shape[-2:]
        n_patches = (H // self.cfg.patch_size) * (W // self.cfg.patch_size)
        if P == n_patches + patch_start_idx and patch_start_idx > 0:
            tokens = tokens[:, :, patch_start_idx:]
        rgb = self.decoder.decode_images(tokens.reshape(B * S, -1, D), (H, W))
        rgb = rgb.view(B, S, 3, H, W).permute(0, 1, 3, 4, 2)
        conf = torch.zeros(B, S, H, W, device=rgb.device, dtype=rgb.dtype)
        return rgb, conf


def load_mae_rgb_head(ckpt_path: str, device="cpu") -> VGGTMAERGBHead:
    """Rebuild a trained RGB decoder from a checkpoint of ``engine/trainer_vggt_rgb_mae_gan.py``;
    the architecture is taken from the checkpoint.

    Loads the EMA weights (``ema_model_state_dict``; released checkpoints contain only
    those), or the online weights of a checkpoint without an EMA entry.

        head = load_mae_rgb_head("checkpoints/rgb_head_vitb.pt", device="cuda").eval()
        rgb, _ = head(tokens, images)   # tokens (B, S, 777, 8192) -> rgb (B, S, H, W, 3)

    Input scale: the first operation is a LayerNorm over each 2048-d level slice, so the
    decoder is invariant to a per-token, per-level affine rescaling. Tokens standardised
    per channel must be de-standardised first, and tokens of very small magnitude (e.g.
    on the unit sphere) rescaled to unit variance, where the LayerNorm eps is negligible.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "mae_decoder_config" not in ckpt:
        raise KeyError(f"{ckpt_path} has no 'mae_decoder_config': not an RGB-decoder checkpoint")
    dcfg = dict(ckpt["mae_decoder_config"])
    # Stored for reference only; not fields of MAEDecoderConfig.
    dcfg.pop("input_norm", None)
    dcfg.pop("gradient_checkpointing", None)
    head = VGGTMAERGBHead(MAEDecoderConfig(**dcfg))
    key = "ema_model_state_dict" if ckpt.get("ema_model_state_dict") else "model_state_dict"
    head.load_state_dict(ckpt[key], strict=True)
    return head.to(device)
