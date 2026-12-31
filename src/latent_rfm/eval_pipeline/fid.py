"""FID helpers around ``torchmetrics.image.fid.FrechetInceptionDistance``. One instance is
shared by all runs of a metrics call; each scorer resets it before adding its samples."""

from __future__ import annotations

import numpy as np
import torch


def make_fid(device: torch.device):
    """FID on the 2048-d pool features, taking float images in [0, 1]; ``reset()`` also
    clears the statistics of the real images."""
    from torchmetrics.image.fid import FrechetInceptionDistance

    fid = FrechetInceptionDistance(feature=2048, normalize=True, reset_real_features=True).to(device)
    fid.eval()
    return fid


def image_for_fid(rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    """``(H, W, 3)`` float image in [0, 1] -> ``(1, 3, H, W)`` tensor for ``fid.update``."""
    arr = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous().to(device)


def render_depth_to_rgb(depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Colour-map a depth map ``(H, W)`` for FID: divide by the largest depth inside ``mask``
    (a non-empty boolean mask of valid, positive pixels), apply the turbo colour map and set
    the pixels outside ``mask`` to black. Returns ``(H, W, 3)`` float32 in [0, 1]."""
    import matplotlib.pyplot as plt

    depth = np.asarray(depth, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    norm = np.clip(depth / float(depth[mask].max()), 0.0, 1.0)
    rgb = plt.get_cmap("turbo")(norm)[..., :3].astype(np.float32)
    rgb[~mask] = 0.0
    return rgb
