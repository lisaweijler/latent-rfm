"""Geometry and frame-selection helpers shared by all datasets.

Images are loaded with VGGT's ``load_and_preprocess_images`` ("crop" mode: width resized to
518, height scaled to a multiple of 14 and centre-cropped to at most 518). ``crop_intrinsics``
applies the same transform to K; ``align_to_canonical`` then crops / pads to the canonical
294x518 frame and shifts the principal point to match.
"""

from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

CANONICAL_HW = (294, 518)

#: Overlap between the context and the target views (App. C.5); the keys of the split files.
OVERLAPS = ("high", "low")

#: The evaluation splits shipped with the repository (data/splits/).
SPLITS_DIR = Path(__file__).resolve().parents[3] / "data" / "splits"


def crop_intrinsics(K: np.ndarray, orig_size: Tuple[int, int], target_size: int = 518) -> np.ndarray:
    """Intrinsics of an image of size ``orig_size`` (H, W) after VGGT's "crop" preprocessing."""
    H, W = orig_size
    new_width = target_size
    new_height = round(H * (new_width / W) / 14) * 14
    scale_x = new_width / W
    scale_y = new_height / H
    K_adj = K.copy()
    K_adj[0, 0] *= scale_x
    K_adj[1, 1] *= scale_y
    K_adj[0, 2] *= scale_x
    K_adj[1, 2] *= scale_y
    if new_height > target_size:
        K_adj[1, 2] -= (new_height - target_size) // 2
    return K_adj


def align_to_canonical(images: torch.Tensor, K: torch.Tensor,
                       canonical_hw: Tuple[int, int] = CANONICAL_HW) -> Tuple[torch.Tensor, torch.Tensor]:
    """Centre-crop or pad (with 1.0) ``images`` (..., H, W) to ``canonical_hw`` and shift the
    principal point of ``K`` accordingly. Returns new tensors; dtypes are kept."""
    canonical_h, canonical_w = canonical_hw
    K_adj = K.clone()

    h, w = images.shape[-2], images.shape[-1]
    if h > canonical_h:
        start_y = (h - canonical_h) // 2
        images = images[..., start_y:start_y + canonical_h, :]
        K_adj[1, 2] -= float(start_y)
    elif h < canonical_h:
        pad_top = (canonical_h - h) // 2
        images = F.pad(images, (0, 0, pad_top, canonical_h - h - pad_top), value=1.0)
        K_adj[1, 2] += float(pad_top)

    h, w = images.shape[-2], images.shape[-1]
    if w > canonical_w:
        start_x = (w - canonical_w) // 2
        images = images[..., :, start_x:start_x + canonical_w]
        K_adj[0, 2] -= float(start_x)
    elif w < canonical_w:
        pad_left = (canonical_w - w) // 2
        images = F.pad(images, (pad_left, canonical_w - w - pad_left, 0, 0), value=1.0)
        K_adj[0, 2] += float(pad_left)

    return images, K_adj


def select_context(source: Sequence[int], target: int, n_context: int, protocol: str) -> List[int]:
    """Context frames of an evaluation window, in their canonical order.

    ``v1`` (one-sided): ascending, reversed when the target precedes the sources, so the
    farthest source comes first; the first ``n_context`` are kept.
    ``v2`` (two-sided): ascending; with two context views the outermost pair is kept.
    """
    selected = sorted(source)
    if protocol == "v1":
        if target < selected[0]:
            selected.sort(reverse=True)
        return selected[:n_context]
    if protocol == "v2":
        return [selected[0], selected[-1]] if n_context == 2 else selected
    raise ValueError(f"unknown protocol {protocol!r}")
