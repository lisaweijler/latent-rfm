"""ScanNet++ evaluation windows.

* ``ScanNetppEvalOneSided`` -- one-sided protocol (v1), one sample per (window, target).
* ``ScanNetppEvalTwoSided`` -- two-sided protocol (v2), one sample per (window, target).
* ``ScanNetppEval3D`` -- two-sided windows with both targets in one sample (3D scan generation).

The windows come from ``data/splits/scannetpp_eval_v1.json`` / ``scannetpp_eval_v2.json``::

    v1: {scene: [{"source_sequence": [...], "targets": {"high": [...], "low": [...]}}, ...]}
    v2: {scene: [{"high": {"source_sequence": [...], "targets": [...]} or null, "low": ...}, ...]}

The frame indices refer to the scenes written by ``preprocess/scannetpp_subsample.py``::

    <scene_dir>/<scene>/color/frame_XXXX.jpg
    <scene_dir>/<scene>/pose/frame_XXXX.txt             camera-to-world, 4x4
    <scene_dir>/<scene>/intrinsic/intrinsic_depth.txt   4x4, intrinsics of the frames

A sample holds the context frames followed by the target frame(s)::

    processed_images (S, 3, 294, 518), poses_c2w (S, 4, 4) float32, K (3, 3) of the first frame,
    scene, sequence_idx (S,)
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from vggt.utils.load_fn import load_and_preprocess_images

from latent_rfm.data.common import OVERLAPS, SPLITS_DIR, align_to_canonical, crop_intrinsics, select_context


class ScanNetppEvalOneSided(Dataset):
    protocol = "v1"
    split_file = "scannetpp_eval_v1.json"

    def __init__(self, scene_dir: Union[str, Path], mode: str, n_context_frames: int,
                 eval_json_path: Optional[Union[str, Path]] = None):
        self.mode = mode
        if self.mode not in OVERLAPS:
            raise ValueError(f"mode (overlap) must be one of {OVERLAPS}, got {mode!r}")
        self.scene_dir = Path(scene_dir)
        self.n_context_frames = n_context_frames
        with open(Path(eval_json_path) if eval_json_path is not None else SPLITS_DIR / self.split_file) as f:
            data = json.load(f)
        self.samples = []
        for scene_id, windows in data.items():
            for window in windows:
                entry = self._entry(window)
                if entry is not None:
                    self._add_samples(scene_id, *entry)

    def _entry(self, window) -> Optional[tuple]:
        """(source_sequence, targets) of a window for ``self.mode``, or None."""
        targets = window["targets"][self.mode]
        return (window["source_sequence"], targets) if targets else None

    def _add_samples(self, scene_id: str, source: List[int], targets: List[int]):
        for target in targets:
            self.samples.append({"scene_id": scene_id, "source": source, "targets": [target]})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx) -> Dict:
        sample = self.samples[idx]
        scene = sample["scene_id"]
        root = self.scene_dir / scene
        selected = select_context(sample["source"], sample["targets"][0], self.n_context_frames, self.protocol)
        selected = selected + list(sample["targets"])

        image_paths_all = sorted(p for p in (root / "color").iterdir() if p.is_file())
        image_paths = [image_paths_all[i] for i in selected]
        images = load_and_preprocess_images(image_paths)
        orig = cv2.imread(str(image_paths[0]))
        if orig is None:
            raise RuntimeError(f"Failed to read image: {image_paths[0]}")
        K = crop_intrinsics(np.loadtxt(root / "intrinsic" / "intrinsic_depth.txt")[:3, :3], orig.shape[:2])
        images, K = align_to_canonical(images, torch.from_numpy(K).float())
        poses = torch.stack([torch.tensor(np.loadtxt(root / "pose" / f"frame_{i:04d}.txt")).float()
                             for i in selected])
        return {"processed_images": images, "poses_c2w": poses, "scene": scene,
                "sequence_idx": torch.tensor(selected), "K": K}


class ScanNetppEvalTwoSided(ScanNetppEvalOneSided):
    protocol = "v2"
    split_file = "scannetpp_eval_v2.json"

    def __init__(self, scene_dir, mode, n_context_frames, eval_json_path=None):
        if n_context_frames not in (2, 4):
            raise ValueError(f"v2 windows have 2 or 4 context views, got {n_context_frames}")
        super().__init__(scene_dir, mode, n_context_frames, eval_json_path)

    def _entry(self, window):
        entry = window[self.mode]
        return (entry["source_sequence"], entry["targets"]) if entry else None


class ScanNetppEval3D(ScanNetppEvalTwoSided):
    """Two-sided windows with both targets in one sample: frames are [contexts, target 1, target 2]."""

    def _add_samples(self, scene_id, source, targets):
        self.samples.append({"scene_id": scene_id, "source": source, "targets": [targets[0], targets[1]]})
