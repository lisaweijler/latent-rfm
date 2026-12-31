"""Region-split depth metrics on the common grid (App. C.3-C.4), for ScanNet++.

The predicted depth of the target is aligned to metric depth with one least-squares scale
and shift, fitted on the first context frame (``*_anchor_depth.npy`` against that frame's
ground truth). If that frame has fewer than ``MIN_FIT_PX`` valid pixels, the fit is done on
the target frame instead, so that no sample is dropped. The error metrics are then reported
separately for the visible and the generated region of the visibility mask, together with a
depth FID of the generated region.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch

from . import unify, visibility_mask
from .depth_utils import DEPTH_METRICS, MAX_DEPTH, MIN_DEPTH, depth_errors, fit_scale_shift
from .ground_truth import load_depth
from .pred_files import iter_predictions
from .visibility_mask import GENERATED, VISIBLE
from latent_rfm.eval_pipeline.fid import image_for_fid, render_depth_to_rgb

#: Minimum number of valid pixels for the scale-and-shift fit on the first context frame.
MIN_FIT_PX = 1000


def _valid(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return np.isfinite(gt) & np.isfinite(pred) & (gt > MIN_DEPTH) & (gt < MAX_DEPTH) & (pred > 0)


def evaluate_depth_regions(pred_dir: Path, gt_dir: Path, mask_dir: Path, device: torch.device,
                           fid) -> Optional[dict]:
    """Mean region-split depth metrics of the ``*_pred_depth.npy`` files in ``pred_dir``, or
    None if there are none.

    ``mask_dir`` caches the visibility masks. ``fid`` (a ``make_fid(device)`` instance)
    compares the ground-truth depth with the ground truth in which the generated region is
    replaced by the aligned prediction, both colour-mapped over the valid pixels.
    """
    print(f"[depth-regions] {pred_dir}")
    fid.reset()

    acc_vis: dict[str, list[float]] = {k: [] for k in DEPTH_METRICS}
    acc_gen: dict[str, list[float]] = {k: [] for k in DEPTH_METRICS}
    fractions: list[tuple[float, float, float]] = []  # visible, generated, unknown
    n_fid = 0
    for path, scene, context_ids, target in iter_predictions(pred_dir, "depth"):
        try:
            gt = load_depth(gt_dir, scene, target)
            mask, *fraction = visibility_mask.load_or_compute_mask(mask_dir, Path(gt_dir), scene, context_ids, target)
        except FileNotFoundError as e:
            print(f"[depth-regions] skipping {path.name}: {e}")
            continue
        orig_h, orig_w = gt.shape
        gt_u = unify.unify_depth(gt)
        pred_u = unify.unify_pred_depth(np.load(path).astype(np.float32), orig_h, orig_w)
        valid_pre = _valid(pred_u, gt_u)
        if not valid_pre.any():
            print(f"[depth-regions] skipping {path.name}: no valid pixels")
            continue

        # scale and shift from the first context frame, applied to the target
        gt_anchor = load_depth(gt_dir, scene, context_ids[0])
        anchor_h, anchor_w = gt_anchor.shape
        gt_anchor_u = unify.unify_depth(gt_anchor)
        anchor = np.load(path.with_name(path.name.replace("_pred_depth.npy", "_anchor_depth.npy")))
        anchor_u = unify.unify_pred_depth(anchor.astype(np.float32), anchor_h, anchor_w)
        valid_anchor = _valid(anchor_u, gt_anchor_u)
        try:
            if int(valid_anchor.sum()) < MIN_FIT_PX:
                print(f"[depth-regions] {path.name}: {int(valid_anchor.sum())} valid pixels in the first "
                      f"context frame (< {MIN_FIT_PX}); fitting on the target frame")
                a, b = fit_scale_shift(pred_u, gt_u, valid_pre)
            else:
                a, b = fit_scale_shift(anchor_u, gt_anchor_u, valid_anchor)
        except np.linalg.LinAlgError as e:
            print(f"[depth-regions] skipping {path.name}: scale-and-shift fit failed ({e})")
            continue
        pred_aligned = (a * pred_u + b).astype(np.float32)
        pred_clipped = np.clip(pred_aligned, MIN_DEPTH, MAX_DEPTH)

        valid = valid_pre & np.isfinite(pred_aligned) & (pred_aligned > 0)
        m_vis = valid & (mask == VISIBLE)
        m_gen = valid & (mask == GENERATED)
        fractions.append(tuple(fraction))

        # a region without valid pixels contributes no sample to that region's metrics
        if m_vis.any():
            for k, v in depth_errors(pred_clipped[m_vis], gt_u[m_vis]).items():
                acc_vis[k].append(v)
        if m_gen.any():
            for k, v in depth_errors(pred_clipped[m_gen], gt_u[m_gen]).items():
                acc_gen[k].append(v)
            depth_comp = np.where(m_gen, pred_aligned, gt_u)
            fid.update(image_for_fid(render_depth_to_rgb(gt_u, valid), device), real=True)
            fid.update(image_for_fid(render_depth_to_rgb(depth_comp, valid), device), real=False)
            n_fid += 1

    if not fractions:
        return None
    out = {
        "pct_visible_mean": float(np.mean([f[0] for f in fractions])),
        "pct_generated_mean": float(np.mean([f[1] for f in fractions])),
        "pct_unknown_mean": float(np.mean([f[2] for f in fractions])),
        "num_samples": float(len(fractions)),
        "num_visible_samples": float(len(acc_vis[DEPTH_METRICS[0]])),
        "num_generated_samples": float(len(acc_gen[DEPTH_METRICS[0]])),
    }
    for k in DEPTH_METRICS:
        if acc_vis[k]:
            out[f"{k}_visible"] = float(np.mean(acc_vis[k]))
        if acc_gen[k]:
            out[f"{k}_generated"] = float(np.mean(acc_gen[k]))
    if n_fid > 0:
        with torch.no_grad():
            out["FID_generated"] = float(fid.compute().item())
    return out
