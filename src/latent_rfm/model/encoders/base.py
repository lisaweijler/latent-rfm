"""Latent-encoder adapter: one interface for VGGT-1B and Depth Anything 3.

Training and evaluation obtain tokens through ``LatentEncoder.encode(...).tokens(...)`` and
decode them through ``decode_depth`` / ``decode_pointmap``, so the backbone-specific details
(hook layers, prefix tokens, input normalisation, heads) live in one place.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class EncodedFrames(ABC):
    """Output of one backbone forward, from which token streams are sliced."""

    @abstractmethod
    def tokens(self, frame_sel, include_cam_token: bool = False) -> torch.Tensor:
        """Concatenate the hook layers into one token stream.

        Args:
            frame_sel: selector on the frame dim, e.g. ``-1`` for the last frame or
                ``slice(None)`` for all frames.
            include_cam_token: prepend the per-frame camera token, giving
                ``[cam, patch x P]``. Register tokens (VGGT) are always dropped.

        Returns:
            ``(B, S_sel, T, D)``, or ``(B, T, D)`` when ``frame_sel`` drops the frame dim.
        """


class LatentEncoder(ABC):
    """A frozen geometry backbone, viewed as a producer of multi-level patch tokens."""

    name: str
    has_point_head: bool = True
    # Prefix length of the raw per-frame token stream: VGGT [camera(1), register(4), patch]
    # = 5, DA3 [camera(1), patch] = 1.
    patch_start_idx: int = 5

    @abstractmethod
    def encode(self, images: torch.Tensor) -> EncodedFrames:
        """Run the backbone on ``images``: ``(B, S, 3, H, W)`` with values in ``[0, 1]``."""

    def decode_depth(self, tokens: torch.Tensor, img_h: int, img_w: int):
        """tokens ``(B, S, P, D)`` or ``(B, P, D)``, camera token stripped.

        Returns ``(depth (B, S, H, W, 1), conf (B, S, H, W))``.
        """
        raise NotImplementedError

    def decode_pointmap(self, tokens: torch.Tensor, img_h: int, img_w: int):
        """Returns ``(pointmap (B, S, H, W, 3), conf (B, S, H, W))``. VGGT only."""
        raise NotImplementedError
