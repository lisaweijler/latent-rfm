"""Training mixture of RealEstate10K (chunk format) and ScanNet++."""

import random
from typing import Dict, List

import torch

from latent_rfm.data.common import align_to_canonical
from latent_rfm.data.re10k_chunks.re10k_chunks_dataset_img import RE10KChunkDatasetImage
from latent_rfm.data.scannetpp.scannetpp_dataset_img import ScanNetppDatasetImage


class MixedRE10KChunksScanNetppDatasetImage(torch.utils.data.Dataset):
    """Training split of both datasets behind one index.

    The number of anchors is that of the larger dataset; an anchor is mapped to both datasets
    (modulo their sizes) and every access draws the sample from RealEstate10K with probability
    ``re10k_sampling_prob`` and from ScanNet++ otherwise. Images are cropped / padded to the
    canonical frame and ``K`` is shifted accordingly; the other keys are those of the two
    datasets. The flat index is ``anchor + len_idx * n_anchors`` with
    ``seq_len = seq_lens[len_idx]`` (see ``VariableLengthBatchSampler``).
    """

    def __init__(self, re10k_scene_dir: str, scannetpp_scene_dir: str, seq_lens: List[int],
                 re10k_sampling_prob: float, canonical_img_h: int, canonical_img_w: int):
        if not (0.0 <= re10k_sampling_prob <= 1.0):
            raise ValueError(f"re10k_sampling_prob must be in [0, 1], got {re10k_sampling_prob}")

        self.re10k_ds = RE10KChunkDatasetImage(re10k_scene_dir, split="train", seq_lens=seq_lens)
        self.scannetpp_ds = ScanNetppDatasetImage(scannetpp_scene_dir, split="train", seq_lens=seq_lens)
        self.seq_lens = seq_lens
        self.re10k_sampling_prob = re10k_sampling_prob
        self.canonical_hw = (canonical_img_h, canonical_img_w)

        self._n_re10k = len(self.re10k_ds) // len(seq_lens)
        self._n_scannetpp = len(self.scannetpp_ds) // len(seq_lens)
        if self._n_re10k == 0:
            raise ValueError(f"No RealEstate10K training frames found under {re10k_scene_dir}.")
        if self._n_scannetpp == 0:
            raise ValueError(f"No ScanNet++ training frames found under {scannetpp_scene_dir}.")
        self._n = max(self._n_re10k, self._n_scannetpp)

    def __len__(self) -> int:
        return self._n * len(self.seq_lens)

    def __getitem__(self, idx: int) -> Dict:
        anchor, len_idx = idx % self._n, idx // self._n

        if random.random() < self.re10k_sampling_prob:
            sample = self.re10k_ds[anchor % self._n_re10k + len_idx * self._n_re10k]
        else:
            sample = self.scannetpp_ds[anchor % self._n_scannetpp + len_idx * self._n_scannetpp]

        sample["processed_images"], sample["K"] = align_to_canonical(
            sample["processed_images"], sample["K"], self.canonical_hw
        )
        return sample
