"""Latent-encoder adapters: VGGT-1B and Depth Anything 3 behind one interface."""

from .base import EncodedFrames, LatentEncoder
from .vggt import VGGTEncoder

__all__ = ["EncodedFrames", "LatentEncoder", "VGGTEncoder", "build_encoder"]


def build_encoder(backbone: str, model) -> LatentEncoder:
    """``backbone`` is ``"vggt"`` or ``"da3-large"``; ``model`` the loaded frozen network."""
    if backbone == "vggt":
        return VGGTEncoder(model)
    if backbone == "da3-large":
        from .da3 import DA3Encoder  # needs the depth_anything_3 package

        return DA3Encoder(model)
    raise ValueError(f"unknown latent backbone {backbone!r} (expected 'vggt' or 'da3-large')")
