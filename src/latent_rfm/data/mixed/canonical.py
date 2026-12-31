"""Crop / pad images to the canonical 294x518 frame and shift the intrinsics accordingly."""

from typing import Dict

import torch

from latent_rfm.data.common import align_to_canonical


class CanonicalAlignedImageDataset(torch.utils.data.Dataset):
    """Wraps a training / validation dataset: ``processed_images`` are cropped / padded to
    ``(canonical_img_h, canonical_img_w)`` and the principal point of ``K`` is shifted."""

    def __init__(self, base_dataset: torch.utils.data.Dataset, canonical_img_h: int, canonical_img_w: int):
        self.base_dataset = base_dataset
        self.canonical_hw = (canonical_img_h, canonical_img_w)
        self.seq_lens = base_dataset.seq_lens  # read by VariableLengthBatchSampler

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Dict:
        sample = dict(self.base_dataset[idx])
        sample["processed_images"], sample["K"] = align_to_canonical(
            sample["processed_images"], sample["K"], self.canonical_hw
        )
        return sample
