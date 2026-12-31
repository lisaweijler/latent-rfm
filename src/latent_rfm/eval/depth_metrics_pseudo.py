"""Depth metrics against the backbone's pseudo-depth (App. C.3), for RealEstate10K.

RealEstate10K has no ground-truth depth. The reference is the backbone's depth of the real
target view (``*_ref_depth.npy``, written by presave next to the prediction). Prediction and
reference are mapped onto the common grid and compared on their valid pixels without scale
or shift alignment: both are in the backbone's normalised scale. FID compares the
colour-mapped prediction and reference on the whole image.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

from . import unify
from .depth_utils import DEPTH_METRICS, depth_errors
from .pred_files import iter_predictions
from latent_rfm.eval_pipeline.fid import image_for_fid, render_depth_to_rgb


def evaluate_depth_pseudo(pred_dir: Path, gt_dir: Path, device: torch.device, fid) -> Optional[dict]:
    """Mean whole-image depth metrics of the ``*_pred_depth.npy`` files in ``pred_dir`` against
    their ``*_ref_depth.npy``, or None if there are none. ``fid`` is a ``make_fid(device)``
    instance."""
    print(f"[depth-pseudo] {pred_dir}")
    fid.reset()

    acc: dict[str, list[float]] = {k: [] for k in DEPTH_METRICS}
    for path, scene, _, target in iter_predictions(pred_dir, "depth"):
        ref_path = path.with_name(path.name.replace("_pred_depth.npy", "_ref_depth.npy"))
        gt_rgb = Path(gt_dir) / scene / "color" / f"frame_{target:04d}.jpg"
        if not ref_path.exists() or not gt_rgb.exists():
            print(f"[depth-pseudo] skipping {path.name}: reference depth or target frame missing")
            continue
        with Image.open(gt_rgb) as im:  # only for the size of the original frame
            orig_w, orig_h = im.size

        pred_u = unify.unify_pred_depth(np.load(path).astype(np.float32), orig_h, orig_w)
        ref_u = unify.unify_pred_depth(np.load(ref_path).astype(np.float32), orig_h, orig_w)
        valid = np.isfinite(pred_u) & np.isfinite(ref_u) & (pred_u > 0) & (ref_u > 0)
        if not valid.any():
            print(f"[depth-pseudo] skipping {path.name}: no valid pixels")
            continue
        for k, v in depth_errors(pred_u[valid], ref_u[valid]).items():
            acc[k].append(v)
        fid.update(image_for_fid(render_depth_to_rgb(ref_u, valid), device), real=True)
        fid.update(image_for_fid(render_depth_to_rgb(pred_u, valid), device), real=False)

    n = len(acc["RMSE"])
    if n == 0:
        return None
    out = {k: float(np.mean(v)) for k, v in acc.items()}
    out["num_samples"] = float(n)
    with torch.no_grad():
        out["FID"] = float(fid.compute().item())
    return out
