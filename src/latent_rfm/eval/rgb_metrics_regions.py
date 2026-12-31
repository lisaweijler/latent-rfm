"""Region-split RGB metrics on the common grid (App. C.4), for ScanNet++.

PSNR, SSIM and LPIPS are computed on the visible region of the per-pixel visibility mask;
FID on the prediction composited onto the ground truth over the generated region.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from . import visibility_mask
from .pred_files import iter_predictions
from .rgb_metrics import load_pair, ssim_map
from .visibility_mask import GENERATED, VISIBLE


def _visible_psnr(pred: torch.Tensor, gt: torch.Tensor, m_vis: torch.Tensor) -> float:
    """PSNR from the MSE over the visible pixels (all three channels); capped at 100 dB."""
    mv = m_vis.unsqueeze(0)  # (1, H, W), broadcasts over the channels
    denom = float(mv.sum().item()) * 3.0
    mse = float((((pred - gt) ** 2) * mv).sum().item()) / denom
    return 100.0 if mse <= 1e-12 else float(-10.0 * math.log10(mse))


def _visible_ssim(pred: torch.Tensor, gt: torch.Tensor, m_vis: torch.Tensor) -> float:
    """SSIM map (mean over channels) averaged over the visible pixels."""
    return float(ssim_map(pred, gt).mean(dim=0)[m_vis].mean().item())


def _visible_lpips(pred: torch.Tensor, gt: torch.Tensor, m_vis: torch.Tensor,
                   lpips_model, device: torch.device) -> float:
    """LPIPS (AlexNet) with everything but the visible region set to zero in both images."""
    mvf = m_vis.to(dtype=pred.dtype).unsqueeze(0)
    p = (pred * mvf).to(device).unsqueeze(0) * 2 - 1
    g = (gt * mvf).to(device).unsqueeze(0) * 2 - 1
    with torch.no_grad():
        return float(lpips_model(p, g).item())


def evaluate_rgb_regions(pred_dir: Path, gt_dir: Path, mask_dir: Path, device: torch.device,
                         lpips_model, fid) -> Optional[dict]:
    """Mean region-split RGB metrics of the ``*_pred_rgb.npy`` files in ``pred_dir``, or None
    if there are none.

    ``mask_dir`` caches the visibility masks. ``fid`` (a ``make_fid(device)`` instance)
    compares the ground truth with ``gt * (1 - generated) + pred * generated``.
    """
    print(f"[rgb-regions] {pred_dir}")
    fid.reset()

    psnrs: list[float] = []
    ssims: list[float] = []
    lpipss: list[float] = []
    fractions: list[tuple[float, float, float]] = []  # visible, generated, unknown
    n_fid = 0
    for path, scene, context_ids, target in iter_predictions(pred_dir, "rgb"):
        gt_path = Path(gt_dir) / scene / "color" / f"frame_{target:04d}.jpg"
        if not gt_path.exists():
            print(f"[rgb-regions] skipping {path.name}: ground truth {gt_path} missing")
            continue
        pt, gt = load_pair(path, gt_path)
        try:
            mask, *fraction = visibility_mask.load_or_compute_mask(mask_dir, Path(gt_dir), scene, context_ids, target)
        except FileNotFoundError as e:
            print(f"[rgb-regions] skipping {path.name}: {e}")
            continue
        # the mask is built on the depth maps' grid, the images on the colour frames'
        if mask.shape != tuple(pt.shape[1:]):
            print(f"[rgb-regions] skipping {path.name}: mask {mask.shape} and image "
                  f"{tuple(pt.shape[1:])} are on different grids")
            continue

        m_vis = torch.from_numpy((mask == VISIBLE).astype(np.bool_))
        m_gen = torch.from_numpy((mask == GENERATED).astype(np.bool_))
        fractions.append(tuple(fraction))

        # a target without visible pixels counts as a sample but has no per-pixel metrics
        if m_vis.any():
            psnrs.append(_visible_psnr(pt, gt, m_vis))
            ssims.append(_visible_ssim(pt.to(device), gt.to(device), m_vis.to(device)))
            lpipss.append(_visible_lpips(pt, gt, m_vis, lpips_model, device))

        if m_gen.any():
            mgf = m_gen.to(dtype=pt.dtype).unsqueeze(0)
            with torch.no_grad():
                fake = gt * (1.0 - mgf) + pt * mgf
                fid.update(gt.to(device).unsqueeze(0).clamp(0, 1), real=True)
                fid.update(fake.to(device).unsqueeze(0).clamp(0, 1), real=False)
            n_fid += 1

    if not fractions:
        return None
    out = {
        "pct_visible_mean": float(np.mean([f[0] for f in fractions])),
        "pct_generated_mean": float(np.mean([f[1] for f in fractions])),
        "pct_unknown_mean": float(np.mean([f[2] for f in fractions])),
        "num_samples": float(len(fractions)),
        "num_visible_samples": float(len(psnrs)),
        "num_generated_samples": float(n_fid),
    }
    if psnrs:
        out["PSNR_visible"] = float(np.mean(psnrs))
        out["SSIM_visible"] = float(np.mean(ssims))
        out["LPIPS_visible"] = float(np.mean(lpipss))
    if n_fid > 0:
        with torch.no_grad():
            out["FID_generated"] = float(fid.compute().item())
    return out
