"""VGGT-1B behind the :class:`LatentEncoder` interface."""

from __future__ import annotations

import torch

from latent_rfm.utils.token_extraction import TOKEN_LAYERS, extract_multilayer_tokens

from .base import EncodedFrames, LatentEncoder


class VGGTEncodedFrames(EncodedFrames):
    def __init__(self, agg_list, ps_idx: int):
        self.agg_list = agg_list
        self.ps_idx = ps_idx

    def tokens(self, frame_sel, include_cam_token: bool = False) -> torch.Tensor:
        return extract_multilayer_tokens(
            self.agg_list, self.ps_idx, frame_sel, include_cam_token=include_cam_token
        )


class VGGTEncoder(LatentEncoder):
    """Frozen VGGT-1B aggregator. Per-frame layout ``[camera(1), register(4), patch(P)]``;
    the latent concatenates the 2048-d outputs of the aggregator layers ``TOKEN_LAYERS``."""

    name = "vggt"

    def __init__(self, model):
        self.model = model

    def encode(self, images: torch.Tensor) -> VGGTEncodedFrames:
        # The aggregator applies the ImageNet normalisation itself.
        agg_list, ps_idx = self.model.aggregator(images)
        return VGGTEncodedFrames(agg_list, ps_idx)

    def _decode(self, head, tokens, img_h: int, img_w: int):
        """Run one of VGGT's frozen DPT heads on the latent tokens.

        The head only reads the image tensor's shape, so a broadcast zero stands in for it.
        """
        if tokens.dim() == 3:
            tokens = tokens.unsqueeze(1)
        tokens = tokens.float()
        B, S = tokens.shape[:2]
        images = tokens.new_zeros(()).expand(B, S, 3, img_h, img_w)
        return head(_HookLayers(tokens, TOKEN_LAYERS), images, patch_start_idx=0)

    def decode_depth(self, tokens, img_h: int, img_w: int):
        return self._decode(self.model.depth_head, tokens, img_h, img_w)

    def decode_pointmap(self, tokens, img_h: int, img_w: int):
        return self._decode(self.model.point_head, tokens, img_h, img_w)


class _HookLayers:
    """The latent concatenates the hook layers along the channel axis, while VGGT's DPT
    heads index the aggregator output by layer (``aggregated_tokens_list[layer_idx]``).
    Serves each hook layer's slice under its layer index."""

    def __init__(self, tokens, layers):
        self.tokens = tokens
        self.index = {layer: i for i, layer in enumerate(layers)}
        self.width = tokens.shape[-1] // len(layers)

    def __getitem__(self, layer):
        i = self.index[layer]
        return self.tokens[..., i * self.width:(i + 1) * self.width]
