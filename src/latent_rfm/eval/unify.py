"""The common evaluation grid (App. C.2): RGB, depth and point-map transforms.

Ground truth and predictions are compared on one grid per dataset: the centred
field-of-view intersection of the three image framings compared in the paper (a square
centre crop at 560 px, a 256x256 crop and this method's 294x518; in pixel coordinates of the
original frame), sampled at the coarsest native resolution of the three, so that none is
upsampled. RealEstate10K -> 256x256, ScanNet++ -> 215x256.

RGB is resampled with LANCZOS; depth, point maps and masks with NEAREST, so that invalid
pixels are not blended into valid ones.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

# ---- the three framings of the original frame ----
SQUARE_SIZE = 560              # square framing: shorter side -> 560, centre-cropped to a square
LOWRES_SHAPE = (256, 256)      # low-resolution framing: resized and centre-cropped to 256x256
PRED_WIDTH = 518               # this method: width -> 518, height -> a multiple of 14, ...
PRED_SHAPE = (294, 518)        # ... centre-cropped to (H, W) = 294x518


# ---------------- field of view of each framing, in original pixels (H, W) ----------------
def square_fov_in_original(h: int, w: int) -> tuple[int, int]:
    s = min(h, w)
    return (s, s)


def lowres_fov_in_original(h: int, w: int) -> tuple[int, int]:
    h_out, w_out = LOWRES_SHAPE
    scale = max(h_out / h, w_out / w)
    return (min(int(round(h_out / scale)), h), min(int(round(w_out / scale)), w))


def pred_fov_in_original(h: int, w: int) -> tuple[int, int]:
    canonical_h, canonical_w = PRED_SHAPE
    new_h_s1 = int(round(h * (PRED_WIDTH / w) / 14)) * 14
    h_after_s1 = min(PRED_WIDTH, new_h_s1)
    h_after_s2 = min(canonical_h, h_after_s1)
    h_orig_kept = int(round(h * (h_after_s2 / new_h_s1)))
    w_after_s2 = min(canonical_w, PRED_WIDTH)
    w_orig_kept = int(round(w * (w_after_s2 / PRED_WIDTH)))
    return (h_orig_kept, w_orig_kept)


# ---------------- intersection and common grid ----------------
def compute_intersection_fov_in_original(h: int, w: int) -> tuple[int, int]:
    fovs = [square_fov_in_original(h, w),
            lowres_fov_in_original(h, w),
            pred_fov_in_original(h, w)]
    return (min(f[0] for f in fovs), min(f[1] for f in fovs))


def _min_native_resolution(h: int, w: int) -> float:
    """Coarsest output pixels per original pixel over all framings and both axes."""
    res = []
    g_h, g_w = square_fov_in_original(h, w)
    res += [SQUARE_SIZE / g_h, SQUARE_SIZE / g_w]
    d_h, d_w = lowres_fov_in_original(h, w)
    res += [LOWRES_SHAPE[0] / d_h, LOWRES_SHAPE[1] / d_w]
    o_h, o_w = pred_fov_in_original(h, w)
    res += [PRED_SHAPE[0] / o_h, PRED_SHAPE[1] / o_w]
    return min(res)


def compute_common_grid(h: int, w: int) -> tuple[int, int]:
    """(H, W) of the common grid for original frames of size ``h`` x ``w``."""
    fov_h, fov_w = compute_intersection_fov_in_original(h, w)
    res = _min_native_resolution(h, w)
    return (int(round(fov_h * res)), int(round(fov_w * res)))


# ---------------- RGB (LANCZOS) ----------------
def load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def unify_image(img: Image.Image) -> Image.Image:
    """Ground-truth frame at its original resolution -> common grid."""
    w, h = img.size
    fov_h, fov_w = compute_intersection_fov_in_original(h, w)
    grid_h, grid_w = compute_common_grid(h, w)
    top = (h - fov_h) // 2
    left = (w - fov_w) // 2
    return img.crop((left, top, left + fov_w, top + fov_h)).resize((grid_w, grid_h), Image.LANCZOS)


def unify_pred(pred: Image.Image, orig_h: int, orig_w: int) -> Image.Image:
    """Predicted frame (294x518) -> common grid of an ``orig_h`` x ``orig_w`` original."""
    w_pred, h_pred = pred.size
    fov_h, fov_w = pred_fov_in_original(orig_h, orig_w)
    int_h, int_w = compute_intersection_fov_in_original(orig_h, orig_w)
    crop_h = int(round(int_h * (h_pred / fov_h)))
    crop_w = int(round(int_w * (w_pred / fov_w)))
    top = (h_pred - crop_h) // 2
    left = (w_pred - crop_w) // 2
    grid_h, grid_w = compute_common_grid(orig_h, orig_w)
    return pred.crop((left, top, left + crop_w, top + crop_h)).resize((grid_w, grid_h), Image.LANCZOS)


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """RGB image -> ``(3, H, W)`` float tensor in [0, 1]."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


# ---------------- depth (NEAREST, PIL) ----------------
def _pred_crop(pred: np.ndarray, orig_h: int, orig_w: int) -> tuple[int, int]:
    """Size of the intersection field of view inside a predicted depth or point map."""
    hp, wp = pred.shape[:2]
    fm = pred_fov_in_original(orig_h, orig_w)
    fi = compute_intersection_fov_in_original(orig_h, orig_w)
    return (int(round(fi[0] * hp / fm[0])), int(round(fi[1] * wp / fm[1])))


def _center_crop_resize_nearest(arr: np.ndarray, crop_hw, out_hw) -> np.ndarray:
    h, w = arr.shape[:2]
    ch, cw = crop_hw
    top, left = (h - ch) // 2, (w - cw) // 2
    arr = arr[top:top + ch, left:left + cw]
    if (arr.shape[0], arr.shape[1]) == tuple(out_hw):
        return arr.astype(np.float32)
    im = Image.fromarray(arr.astype(np.float32)).resize((out_hw[1], out_hw[0]), Image.NEAREST)
    return np.asarray(im, dtype=np.float32)


def unify_depth(depth: np.ndarray) -> np.ndarray:
    """Ground-truth depth ``(H, W)`` at its original resolution -> common grid."""
    h, w = depth.shape
    return _center_crop_resize_nearest(depth, compute_intersection_fov_in_original(h, w),
                                       compute_common_grid(h, w))


def unify_pred_depth(pred: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    """Predicted depth ``(294, 518)`` -> common grid of an ``orig_h`` x ``orig_w`` original."""
    return _center_crop_resize_nearest(pred, _pred_crop(pred, orig_h, orig_w),
                                       compute_common_grid(orig_h, orig_w))


# ---------------- point maps (NEAREST, OpenCV) ----------------
def _crop_resize_nearest_pointmap(arr: np.ndarray, crop_hw, out_hw) -> np.ndarray:
    """Centre-crop, then NEAREST-resize an ``(H, W, C)`` array."""
    h, w = arr.shape[:2]
    ch, cw = crop_hw
    top, left = (h - ch) // 2, (w - cw) // 2
    cropped = arr[top:top + ch, left:left + cw]
    if (cropped.shape[0], cropped.shape[1]) == tuple(out_hw):
        return cropped.astype(np.float32)
    out = cv2.resize(cropped.astype(np.float32), (out_hw[1], out_hw[0]), interpolation=cv2.INTER_NEAREST)
    # cv2.resize drops a trailing singleton channel (validity masks); put it back
    if out.ndim == 2 and arr.ndim == 3 and arr.shape[-1] == 1:
        out = out[..., None]
    return out.astype(np.float32)


def unify_gt_pointmap(pm: np.ndarray) -> np.ndarray:
    """Ground-truth point map ``(H, W, 3)`` at its original resolution -> common grid.

    Also used for the validity mask (``depth > 0`` as ``(H, W, 1)``), which must be resampled
    the same way: pixels without depth back-project to the camera centre."""
    h, w = pm.shape[:2]
    return _crop_resize_nearest_pointmap(pm, compute_intersection_fov_in_original(h, w),
                                         compute_common_grid(h, w))


def unify_pred_pointmap(pred: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    """Predicted point map ``(294, 518, 3)`` -> common grid of an ``orig_h`` x ``orig_w`` original."""
    return _crop_resize_nearest_pointmap(pred, _pred_crop(pred, orig_h, orig_w),
                                         compute_common_grid(orig_h, orig_w))
