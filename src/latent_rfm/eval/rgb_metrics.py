"""Whole-image RGB metrics on the common grid (App. C.2): PSNR, SSIM, LPIPS and FID.

Used for RealEstate10K, which has no ground-truth depth to split the image into a visible
and a generated region. Also holds the loading and SSIM code shared with the region metrics.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import unify
from .pred_files import iter_predictions


def to_float01_rgb(arr):
    """Map a predicted RGB array to [0, 1], inferring its range:

    1. ``max > 2.0``  -> bytes in [0, 255];
    2. ``min < -0.5`` -> [-1, 1];
    3. otherwise      -> [0, 1], possibly overshooting slightly (the RGB decoder has no
       final sigmoid), which the clip removes.
    """
    arr = arr.astype(np.float32)
    vmin = float(arr.min())
    vmax = float(arr.max())

    if vmax > 2.0:
        out = arr / 255.0
    elif vmin < -0.5:
        out = (arr + 1.0) / 2.0
    else:
        out = arr

    return np.clip(out, 0.0, 1.0)


def load_pair(pred_path: Path, gt_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Prediction (``*_pred_rgb.npy``, quantised to 8 bit) and ground-truth frame on the
    common grid, as ``(3, H, W)`` tensors in [0, 1]."""
    pred = to_float01_rgb(np.load(pred_path))
    pred = Image.fromarray((pred * 255.0).round().clip(0, 255).astype(np.uint8), mode="RGB")
    gt = unify.load_rgb(gt_path)
    orig_w, orig_h = gt.size
    return unify.pil_to_tensor(unify.unify_pred(pred, orig_h, orig_w)), unify.pil_to_tensor(unify.unify_image(gt))


def compute_psnr(pred: torch.Tensor, gt: torch.Tensor) -> float:
    mse = torch.mean((pred - gt) ** 2).item()
    return 100.0 if mse <= 1e-12 else float(-10.0 * math.log10(mse))


def _gauss1d(k: int = 11, sigma: float = 1.5) -> torch.Tensor:
    c = torch.arange(k).float() - k // 2
    g = torch.exp(-(c ** 2) / (2 * sigma * sigma))
    return g / g.sum()


def ssim_map(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Per-pixel SSIM of two ``(3, H, W)`` images in [0, 1]: 11x11 Gaussian window
    (sigma 1.5), C1 = 0.01^2, C2 = 0.03^2, zero padding so the map keeps the input size."""
    dev, dt = pred.device, pred.dtype
    g = _gauss1d().to(device=dev, dtype=dt)
    kernel = torch.outer(g, g).expand(3, 1, 11, 11).contiguous()
    pb, gb = pred.unsqueeze(0), gt.unsqueeze(0)
    pad = 5
    mx = F.conv2d(pb, kernel, padding=pad, groups=3)
    my = F.conv2d(gb, kernel, padding=pad, groups=3)
    mx2, my2, mxy = mx * mx, my * my, mx * my
    sx2 = F.conv2d(pb * pb, kernel, padding=pad, groups=3) - mx2
    sy2 = F.conv2d(gb * gb, kernel, padding=pad, groups=3) - my2
    sxy = F.conv2d(pb * gb, kernel, padding=pad, groups=3) - mxy
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mxy + c1) * (2 * sxy + c2)) / ((mx2 + my2 + c1) * (sx2 + sy2 + c2))
    return ssim.squeeze(0)


def compute_ssim(pred: torch.Tensor, gt: torch.Tensor) -> float:
    return float(ssim_map(pred, gt).mean().item())


def evaluate_rgb(pred_dir: Path, gt_dir: Path, device: torch.device, lpips_model, fid) -> Optional[dict]:
    """Mean whole-image RGB metrics of the ``*_pred_rgb.npy`` files in ``pred_dir``, or None
    if there are none. ``fid`` is a ``make_fid(device)`` instance."""
    print(f"[rgb] {pred_dir}")
    fid.reset()

    psnrs: list[float] = []
    ssims: list[float] = []
    lpipss: list[float] = []
    for path, scene, _, target in iter_predictions(pred_dir, "rgb"):
        gt_path = Path(gt_dir) / scene / "color" / f"frame_{target:04d}.jpg"
        if not gt_path.exists():
            print(f"[rgb] skipping {path.name}: ground truth {gt_path} missing")
            continue
        pt, gt = load_pair(path, gt_path)

        psnrs.append(compute_psnr(pt, gt))
        ssims.append(compute_ssim(pt.to(device), gt.to(device)))
        with torch.no_grad():
            # LPIPS (AlexNet) takes images in [-1, 1]
            p = pt.to(device).unsqueeze(0) * 2 - 1
            g = gt.to(device).unsqueeze(0) * 2 - 1
            lpipss.append(float(lpips_model(p, g).item()))
            fid.update(gt.to(device).unsqueeze(0).clamp(0, 1), real=True)
            fid.update(pt.to(device).unsqueeze(0).clamp(0, 1), real=False)

    n = len(psnrs)
    if n == 0:
        return None
    with torch.no_grad():
        return {
            "PSNR": float(sum(psnrs) / n),
            "SSIM": float(sum(ssims) / n),
            "LPIPS": float(sum(lpipss) / n),
            "num_samples": float(n),
            "FID": float(fid.compute().item()),
        }
