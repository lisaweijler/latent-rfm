"""Per-pixel visibility mask of a target view (App. C.4), for ScanNet++.

The ground-truth depth of the target is back-projected to world space and projected into
every context view. A target pixel is VISIBLE if in at least one context view the
ground-truth depth at the reprojected pixel agrees with the projected depth within
``TAU`` (relative); GENERATED if it has valid depth but is seen by no context view; UNKNOWN
if its depth is invalid.

The mask is computed at the resolution of the depth maps, then centre-cropped and
NEAREST-resized onto the common grid (``unify``). It does not depend on the evaluated model
and is shared by the RGB and depth metrics; each mask is cached as a compressed ``.npz``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from . import unify
from .ground_truth import load_depth, load_depth_intrinsics, load_pose

# Region codes.
UNKNOWN = 0
VISIBLE = 1
GENERATED = 2

#: Relative depth tolerance of the visibility test.
TAU = 0.05


def compute_visible_mask(gt_dir: Path, scene: str, target_id: int, context_ids: Sequence[int]) -> np.ndarray:
    """Visibility mask at the resolution of the depth maps: ``(H, W)`` int8 region codes."""
    K = load_depth_intrinsics(gt_dir, scene)  # one matrix per scene
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    gt_target = load_depth(gt_dir, scene, target_id)
    H, W = gt_target.shape
    pose_target = load_pose(gt_dir, scene, target_id)
    R_t = pose_target[:3, :3]
    t_t = pose_target[:3, 3]

    # back-project the target pixels (centres at integer coordinates) to world space
    yy, xx = np.meshgrid(
        np.arange(H, dtype=np.float32),
        np.arange(W, dtype=np.float32),
        indexing="ij",
    )
    cam_x = (xx - cx) / fx * gt_target
    cam_y = (yy - cy) / fy * gt_target
    pts_cam_t = np.stack([cam_x, cam_y, gt_target], axis=-1)  # (H, W, 3)
    pts_world = pts_cam_t @ R_t.T + t_t

    valid_target = gt_target > 0
    visible = np.zeros((H, W), dtype=bool)

    for ctx_id in context_ids:
        try:
            depth_ctx = load_depth(gt_dir, scene, ctx_id)
            pose_ctx = load_pose(gt_dir, scene, ctx_id)
        except FileNotFoundError as e:
            print(f"[visibility] {scene} target {target_id}: context {ctx_id} ignored ({e})")
            continue

        H_c, W_c = depth_ctx.shape
        R_c = pose_ctx[:3, :3]
        t_c = pose_ctx[:3, 3]
        pts_cam_c = (pts_world - t_c) @ R_c  # = R_c^T (pts_world - t_c)
        z_c = pts_cam_c[..., 2]
        z_safe = np.where(z_c > 1e-8, z_c, 1e-8)
        u_c = fx * pts_cam_c[..., 0] / z_safe + cx
        v_c = fy * pts_cam_c[..., 1] / z_safe + cy

        in_front = z_c > 1e-4
        finite = np.isfinite(u_c) & np.isfinite(v_c)
        in_img = finite & (u_c >= 0) & (u_c <= W_c - 1) & (v_c >= 0) & (v_c <= H_c - 1)
        candidate = in_front & in_img & valid_target
        if not candidate.any():
            continue

        # Clip before rounding so that the integer cast is defined everywhere; pixels outside
        # ``candidate`` are not used.
        u_safe = np.where(finite, u_c, 0.0)
        v_safe = np.where(finite, v_c, 0.0)
        u_int = np.round(np.clip(u_safe, 0.0, W_c - 1)).astype(np.int32)
        v_int = np.round(np.clip(v_safe, 0.0, H_c - 1)).astype(np.int32)
        d_sampled = depth_ctx[v_int, u_int]
        d_valid = d_sampled > 0

        depth_ok = np.abs(z_c - d_sampled) < (TAU * d_sampled)
        visible |= candidate & d_valid & depth_ok

    mask = np.full((H, W), UNKNOWN, dtype=np.int8)
    mask[valid_target & visible] = VISIBLE
    mask[valid_target & ~visible] = GENERATED
    return mask


def unify_mask(mask: np.ndarray) -> np.ndarray:
    """Mask at the resolution of the depth maps -> common grid (centre crop, NEAREST), int8."""
    h, w = mask.shape
    fov_h, fov_w = unify.compute_intersection_fov_in_original(h, w)
    grid_h, grid_w = unify.compute_common_grid(h, w)

    top = (h - fov_h) // 2
    left = (w - fov_w) // 2
    cropped = mask[top:top + fov_h, left:left + fov_w]
    if (cropped.shape[0], cropped.shape[1]) == (grid_h, grid_w):
        return cropped.astype(np.int8)
    pil = Image.fromarray(cropped.astype(np.uint8), mode="L")
    return np.asarray(pil.resize((grid_w, grid_h), Image.NEAREST), dtype=np.int8)


def load_or_compute_mask(mask_dir: Path, gt_dir: Path, scene: str, context_ids: Sequence[int],
                         target_id: int) -> tuple[np.ndarray, float, float, float]:
    """Return ``(mask, visible, generated, unknown)``: the mask on the common grid (computed
    on first use and cached in ``mask_dir``) and the fraction of its pixels in each region."""
    context = "_".join(str(int(i)) for i in context_ids)
    cache = Path(mask_dir) / f"{scene}__src_{context}__tgt_{int(target_id)}.npz"
    if cache.exists():
        mask = np.load(cache)["mask"].astype(np.int8)
    else:
        mask = unify_mask(compute_visible_mask(gt_dir, scene, target_id, context_ids))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, mask=mask)

    n_total = int(mask.size)
    pct_vis = float((mask == VISIBLE).sum()) / n_total
    pct_gen = float((mask == GENERATED).sum()) / n_total
    pct_unk = float((mask == UNKNOWN).sum()) / n_total
    return mask, pct_vis, pct_gen, pct_unk
