"""Ground-truth loaders for the per-scene folder format written by ``preprocess/``:
``{scene}/depth/frame_XXXX.png``, ``{scene}/pose/frame_XXXX.txt`` and ``{scene}/intrinsic/``."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def load_depth(gt_dir: Path, scene: str, frame: int) -> np.ndarray:
    """Depth map of one frame in metres, ``(H, W)`` float32; 0 marks invalid pixels.
    The PNGs store millimetres."""
    path = Path(gt_dir) / scene / "depth" / f"frame_{int(frame):04d}.png"
    raw = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH)
    if raw is None:
        raise FileNotFoundError(f"cannot read depth map {path}")
    return raw.astype(np.float32) / 1000.0


def load_pose(gt_dir: Path, scene: str, frame: int) -> np.ndarray:
    """4x4 camera-to-world pose (OpenCV convention), float64."""
    return np.loadtxt(Path(gt_dir) / scene / "pose" / f"frame_{int(frame):04d}.txt")


def load_depth_intrinsics(gt_dir: Path, scene: str, frame: Optional[int] = None) -> np.ndarray:
    """3x3 intrinsics of the depth maps, float64: one matrix per scene (ScanNet++), or the
    matrix of ``frame`` where intrinsics are stored per frame (ETH3D)."""
    name = "intrinsic_depth.txt" if frame is None else f"intrinsic_depth_frame_{int(frame):04d}.txt"
    return np.loadtxt(Path(gt_dir) / scene / "intrinsic" / name)[:3, :3]
