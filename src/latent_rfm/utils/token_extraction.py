"""VGGT token extraction, shared by the trainers and the evaluator.

VGGT aggregator per-frame token layout: [camera(1), register(4), patch(P)],
i.e. camera token = index 0, patch tokens start at ``ps_idx`` (= 5).
We concatenate the feature dims of aggregator layers ``TOKEN_LAYERS`` into one
(4 x 2048 = 8192)-dim token stream.

``include_cam_token=False`` gives the patch tokens only,
``torch.cat([agg[i][..., ps_idx:, :] for i in TOKEN_LAYERS], dim=-1)``;
``include_cam_token=True`` prepends the camera token per frame:
per-frame layout becomes ``[cam, patch x P]`` (registers are always dropped).
"""

from __future__ import annotations

import torch

TOKEN_LAYERS = (4, 11, 17, 23)


def extract_multilayer_tokens(
    agg_list,
    ps_idx: int,
    frame_sel,
    include_cam_token: bool = False,
    layer_idx=TOKEN_LAYERS,
) -> torch.Tensor:
    """Concatenate selected aggregator layers' tokens along the feature dim.

    Args:
        agg_list: aggregator output list; each entry (B, S, ps_idx + P, C).
        ps_idx: patch start index (1 camera + 4 register tokens => 5).
        frame_sel: frame selector — ``slice(None)`` for all frames (sources),
            ``-1`` for the last frame (target). Any indexing expression valid
            on dim=1 works; the token dim is indexed on dim=-2 afterwards.
        include_cam_token: prepend the camera token (index 0) per frame.
        layer_idx: which aggregator layers to concatenate (feature dim).

    Returns:
        (B, S_sel, T, C * len(layer_idx)) or (B, T, ...) when ``frame_sel``
        drops the frame dim (e.g. ``-1``), with T = P (+1 with cam token).
    """
    def _slice(layer):
        x = layer[:, frame_sel]
        patches = x[..., ps_idx:, :]
        if not include_cam_token:
            return patches
        return torch.cat([x[..., 0:1, :], patches], dim=-2)

    return torch.cat([_slice(agg_list[i]) for i in layer_idx], dim=-1)


def strip_cam_token(tokens: torch.Tensor, enabled: bool) -> torch.Tensor:
    """Drop the per-frame camera token (index 0 on the token dim, dim=-2)
    before decoding.

    Works on (B, T, D) and (B, S, T, D). No-op when ``enabled`` is False. The
    decoders reshape T into the 21x37 patch grid and must never see the camera slot.
    """
    if not enabled:
        return tokens
    return tokens[..., 1:, :]
