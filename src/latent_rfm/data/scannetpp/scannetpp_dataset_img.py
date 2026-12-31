"""ScanNet++ training / validation dataset.

Reads the output of ``preprocess/scannetpp_subsample.py``::

    <scene_dir>/splits/nvs_sem_train.txt, nvs_sem_val.txt   scene ids, one per line
    <scene_dir>/<scene>/color/frame_XXXX.jpg                undistorted DSLR frames
    <scene_dir>/<scene>/pose/frame_XXXX.txt                 camera-to-world, 4x4
    <scene_dir>/<scene>/intrinsic/intrinsic_depth.txt       4x4, intrinsics of the frames
"""

import random
from pathlib import Path
from typing import Dict, List, Union

import cv2
import numpy as np
import torch
from vggt.utils.load_fn import load_and_preprocess_images

from latent_rfm.data.common import crop_intrinsics

_SPLIT_FILES = {"train": "nvs_sem_train.txt", "val": "nvs_sem_val.txt"}


class ScanNetppDatasetImage(torch.utils.data.Dataset):
    """Sequences of ``seq_len`` frames of one scene.

    Every frame of every scene is the anchor (first frame) of one sample per sequence length;
    the other ``seq_len - 1`` frames are drawn at random from the same scene. The flat index
    is ``anchor + len_idx * n_anchors`` with ``seq_len = seq_lens[len_idx]`` (see
    ``VariableLengthBatchSampler``).

    Output per sample::

        processed_images: (S, 3, H, W)   VGGT-preprocessed, width 518
        poses_c2w:        (S, 4, 4) float64
        scene:            scene id
        sequence_idx:     (S,) frame numbers
        K:                (3, 3) float64, intrinsics of the preprocessed anchor frame
    """

    def __init__(self, scene_dir: Union[str, Path], split: str, seq_lens: List[int]):
        if split not in _SPLIT_FILES:
            raise ValueError(f"Dataset split '{split}' not supported. Use 'train' or 'val'.")
        scene_dir = Path(scene_dir)
        self.seq_lens = seq_lens

        scene_ids = set((scene_dir / "splits" / _SPLIT_FILES[split]).read_text().splitlines())
        scene_paths = sorted(p for p in scene_dir.iterdir() if p.is_dir() and p.name in scene_ids)
        # (scene_path, frame_path) of every frame of every scene
        self._frame_index: List[tuple] = [
            (scene_path, frame_path)
            for scene_path in scene_paths
            for frame_path in sorted((scene_path / "color").iterdir())
            if frame_path.is_file()
        ]

    def __len__(self) -> int:
        return len(self._frame_index) * len(self.seq_lens)

    def __getitem__(self, idx) -> Dict:
        n = len(self._frame_index)
        scene_path, anchor_frame = self._frame_index[idx % n]
        seq_len = self.seq_lens[idx // n]

        other_frames: List[Path] = sorted(
            p for p in (scene_path / "color").iterdir() if p.is_file() and p != anchor_frame
        )
        selected = [anchor_frame] + random.sample(other_frames, seq_len - 1)
        # frame_XXXX.jpg -> XXXX
        frame_nums = [int(p.stem.split("_")[-1]) for p in selected]

        images = load_and_preprocess_images(selected)

        orig_img = cv2.imread(str(selected[0]))
        if orig_img is None:
            raise RuntimeError(f"Failed to read image: {selected[0]}")
        K = np.loadtxt(scene_path / "intrinsic" / "intrinsic_depth.txt")[:3, :3]
        K_adj = crop_intrinsics(K, orig_img.shape[:2])

        poses_c2w = [
            torch.tensor(np.loadtxt(scene_path / "pose" / f"frame_{i:04d}.txt"), dtype=torch.float64)
            for i in frame_nums
        ]

        return {
            "processed_images": images,
            "poses_c2w": torch.stack(poses_c2w, dim=0),
            "scene": scene_path.name,
            "sequence_idx": torch.tensor(frame_nums),
            "K": torch.tensor(K_adj),
        }
