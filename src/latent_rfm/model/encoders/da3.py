"""Depth Anything 3 (Large) behind the :class:`LatentEncoder` interface.

The latent is, per hook layer,

    y = [ local || trunk_LN(global) ]        # 2048-d

i.e. what ``DinoVisionTransformer.get_intermediate_layers`` returns: the trunk's final
LayerNorm is applied to the global half only. This is the space DA3's DualDPT head reads, so
generated tokens are decoded without conversion. The camera token is returned before that
norm. Four hook layers give 4 x 2048 = 8192 channels on a 14-px patch grid, the same shape
as the VGGT latent.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch

from .base import EncodedFrames, LatentEncoder

# DA3 expects ImageNet-normalised images.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class DA3EncodedFrames(EncodedFrames):
    """The ``(patch_tokens, camera_token)`` pairs of the hook layers of one backbone forward."""

    def __init__(self, levels: Sequence[Tuple[torch.Tensor, torch.Tensor]]):
        self.levels = list(levels)

    def tokens(self, frame_sel, include_cam_token: bool = False) -> torch.Tensor:
        patches = torch.cat([lvl[0] for lvl in self.levels], dim=-1)   # (B, S, P, 8192)
        if include_cam_token:
            cam = torch.cat([lvl[1] for lvl in self.levels], dim=-1)   # (B, S, 8192)
            patches = torch.cat([cam.unsqueeze(-2), patches], dim=-2)
        return patches[:, frame_sel]


class DA3Encoder(LatentEncoder):
    """Frozen DA3-Large backbone. Per-frame layout ``[camera(1), patch(P)]``."""

    name = "da3-large"
    has_point_head = False  # the DualDPT head predicts depth (and rays), no point map
    patch_start_idx = 1

    def __init__(self, model):
        """``model`` is a ``DepthAnything3Net`` (``model.backbone`` is the DINOv2 wrapper)."""
        self.model = model
        self.backbone = model.backbone
        self.num_blocks = len(model.backbone.out_layers)  # hook layers = latent blocks (4)
        dev = next(model.parameters()).device
        self._mean = torch.tensor(_IMAGENET_MEAN, device=dev).view(1, 1, 3, 1, 1)
        self._std = torch.tensor(_IMAGENET_STD, device=dev).view(1, 1, 3, 1, 1)

    def decode_depth(self, tokens, img_h: int, img_w: int):
        """Frozen DualDPT read-out. The head starts with a LayerNorm per latent block, so
        layer-normalised tokens of any radius can be fed in directly."""
        if tokens.dim() == 3:
            tokens = tokens.unsqueeze(1)
        elif tokens.dim() != 4:
            raise ValueError(f"expected (B, P, D) or (B, S, P, D), got {tuple(tokens.shape)}")
        levels = list(torch.split(tokens, tokens.shape[-1] // self.num_blocks, dim=-1))
        out = self.model.head([(lvl, None) for lvl in levels], img_h, img_w,
                              patch_start_idx=0)
        return out["depth"].unsqueeze(-1), out["depth_conf"]

    def encode(self, images: torch.Tensor) -> DA3EncodedFrames:
        images = (images - self._mean.to(images.dtype)) / self._std.to(images.dtype)
        # Per hook layer: (patch tokens, camera token); the patch tokens come without prefix.
        levels, _ = self.backbone(images, cam_token=None)
        return DA3EncodedFrames(levels)


def load_da3(backbone: str = "da3-large", device=None):
    if backbone != "da3-large":
        raise ValueError(f"unknown DA3 backbone {backbone!r}; expected 'da3-large'")
    return load_da3_large(device=device)


def load_da3_large(device=None, repo_id: str = "depth-anything/DA3-Large"):
    """Frozen DA3-Large from the Hugging Face hub, built from ``config.json`` and
    ``model.safetensors`` (this avoids the extra dependencies of the ``depth_anything_3`` API).

    The released weights lack six LayerNorm affines of the auxiliary ray branch
    (``head.scratch.output_conv2_aux.{1,2,3}.2.*``), which is not used here.
    """
    import json
    import logging

    from huggingface_hub import snapshot_download
    from omegaconf import OmegaConf
    from safetensors.torch import load_file

    from depth_anything_3.cfg import create_object

    snap = snapshot_download(repo_id)
    cfg = OmegaConf.create(json.load(open(f"{snap}/config.json"))["config"])
    model = create_object(cfg)
    state = load_file(f"{snap}/model.safetensors")
    missing, unexpected = model.load_state_dict(
        {k[len("model."):]: v for k, v in state.items() if k.startswith("model.")},
        strict=False,
    )
    if unexpected:
        raise RuntimeError(f"unexpected keys loading {repo_id}: {unexpected[:5]}")
    expected_missing = {
        f"head.scratch.output_conv2_aux.{i}.2.{w}" for i in (1, 2, 3) for w in ("weight", "bias")
    }
    if set(missing) - expected_missing:
        raise RuntimeError(f"missing keys loading {repo_id}: {sorted(set(missing) - expected_missing)[:5]}")
    logging.info("loaded %s", repo_id)

    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    return model.to(device) if device is not None else model
