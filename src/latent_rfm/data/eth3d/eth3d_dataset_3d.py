"""ETH3D windows for the 3D scan generation evaluation (out of distribution).

One sample per window: the two context views followed by both target views. The windows
come from ``data/splits/eth3d_eval_3d.json`` (low overlap only)::

    {scene: [{"low": {"source_sequence": [c1, c2], "targets": [t1, t2]}}]}

The frame indices refer to the scenes written by ``preprocess/convert_eth3d.py``::

    <scene_dir>/<scene>/color/frame_XXXX.jpg
    <scene_dir>/<scene>/pose/frame_XXXX.txt                            camera-to-world, 4x4
    <scene_dir>/<scene>/intrinsic/intrinsic_color_frame_XXXX.txt       4x4, one per frame

ETH3D scenes are about 7x larger than the training scenes, so camera translations are
normalised per window: all cameras are expressed relative to the first context camera and
divided by the largest absolute translation coordinate (the farthest camera ends at 1).
"""

import json
import warnings
from pathlib import Path
from typing import Dict, Optional, Union

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from vggt.utils.load_fn import load_and_preprocess_images

from latent_rfm.data.common import SPLITS_DIR, align_to_canonical, crop_intrinsics, select_context

_DEFAULT_EVAL_JSON = SPLITS_DIR / "eth3d_eval_3d.json"


def farthest_camera_scale(poses_c2w: torch.Tensor) -> Optional[float]:
    """Largest |translation coordinate| of all cameras relative to camera 0 (None if degenerate)."""
    rel = torch.linalg.inv(poses_c2w[0]) @ poses_c2w
    s = float(rel[:, :3, 3].abs().max().item())
    return s if s > 0 and s == s else None


class ETH3DEval3D(Dataset):
    """Output per sample (2 context views + 2 targets)::

        processed_images: (4, 3, 294, 518)
        poses_c2w:        (4, 4, 4) float64, translations normalised (see module docstring)
        scene, sequence_idx (4,), K (3, 3) of the first frame
    """

    def __init__(self, scene_dir: Union[str, Path], mode: str, n_context_frames: int,
                 eval_json_path: Optional[Union[str, Path]] = None):
        if n_context_frames != 2:
            raise ValueError(f"ETH3D windows have 2 context views, got {n_context_frames}")
        self.scene_dir = Path(scene_dir)
        self.mode = mode
        self.n_context_frames = n_context_frames

        eval_path = Path(eval_json_path) if eval_json_path is not None else _DEFAULT_EVAL_JSON
        if not eval_path.is_file():
            raise FileNotFoundError(f"ETH3D window list not found: {eval_path}")
        self.samples, missing = [], []
        for scene_id, windows in json.loads(eval_path.read_text()).items():
            if not (self.scene_dir / scene_id).is_dir():
                missing.append(scene_id)
                continue
            for window in windows:
                entry = window.get(self.mode)
                if entry:
                    self.samples.append({"scene_id": scene_id, "source": entry["source_sequence"],
                                         "targets": entry["targets"][:2]})
        if missing:
            warnings.warn(f"ETH3D: scenes not found under {self.scene_dir}: {missing}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx) -> Dict:
        sample = self.samples[idx]
        scene = sample["scene_id"]
        root = self.scene_dir / scene

        selected = select_context(sample["source"], sample["targets"][0], self.n_context_frames, "v2")
        selected = selected + sample["targets"]

        image_paths = [root / "color" / f"frame_{i:04d}.jpg" for i in selected]
        images = load_and_preprocess_images([str(p) for p in image_paths])
        first = cv2.imread(str(image_paths[0]))
        if first is None:
            raise RuntimeError(f"Failed to read image: {image_paths[0]}")
        # one intrinsics matrix per window: the first frame's
        K = np.loadtxt(root / "intrinsic" / f"intrinsic_color_frame_{selected[0]:04d}.txt")[:3, :3]
        images, k = align_to_canonical(images, torch.from_numpy(crop_intrinsics(K, first.shape[:2])).float())

        poses = torch.stack([torch.tensor(np.loadtxt(root / "pose" / f"frame_{i:04d}.txt")) for i in selected])
        poses = poses.to(dtype=torch.float64)
        s = farthest_camera_scale(poses)
        if s is not None:
            poses[:, :3, 3] /= s

        return {"processed_images": images, "poses_c2w": poses, "scene": scene,
                "sequence_idx": torch.tensor(selected, dtype=torch.long), "K": k}
