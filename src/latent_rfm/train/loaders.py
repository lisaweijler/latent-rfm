"""Data loaders for training on the ScanNet++ + RealEstate10K mixture.

Shared by the two training entry points and ``scripts/precompute_token_stats_euclidean.py``,
so the Euclidean token statistics are computed on the training data.
"""

import random

import numpy as np
import torch

from latent_rfm.data.collator import SequenceCollator
from latent_rfm.data.mixed.canonical import CanonicalAlignedImageDataset
from latent_rfm.data.mixed.mixed_chunk_dataset_img import MixedRE10KChunksScanNetppDatasetImage
from latent_rfm.data.re10k_chunks.re10k_chunks_dataset_img import RE10KChunkDatasetImage
from latent_rfm.data.sampler import VariableLengthBatchSampler
from latent_rfm.data.scannetpp.scannetpp_dataset_img import ScanNetppDatasetImage


def worker_init_fn(worker_id):
    """Distinct numpy / random seeds per worker and per rank."""
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    seed = (torch.initial_seed() % 2**32 + rank * 100000) % 2**32
    np.random.seed(seed)
    random.seed(seed)


def get_mixed_loaders(cfg, world_size, rank):
    """Returns ``(train_loader, val_loader_scannetpp, train_sampler, val_loader_re10k)`` for
    process ``rank`` of ``world_size``.

    Training samples come from RealEstate10K (chunk format) with probability
    ``dataset.re10k_sampling_prob`` and from ScanNet++ otherwise; sequence lengths are drawn
    from ``dataset.seq_lens`` (2-5 frames: 1-4 context views + the target).
    """
    if not cfg.train.re10k_data_dpath:
        raise ValueError("train.re10k_data_dpath is required (ScanNet++ + RealEstate10K training)")
    seq_lens = list(cfg.dataset.seq_lens)
    scannetpp_root = cfg.train.scannetpp_data_dpath or cfg.train.data_dpath
    canonical = dict(canonical_img_h=cfg.dataset.canonical_img_h, canonical_img_w=cfg.dataset.canonical_img_w)
    bs, nw = cfg.train.batch_size, cfg.train.num_workers

    train_ds = MixedRE10KChunksScanNetppDatasetImage(
        re10k_scene_dir=cfg.train.re10k_data_dpath, scannetpp_scene_dir=scannetpp_root,
        seq_lens=seq_lens, re10k_sampling_prob=cfg.dataset.re10k_sampling_prob, **canonical)
    val_ds = CanonicalAlignedImageDataset(ScanNetppDatasetImage(scannetpp_root, split="val", seq_lens=seq_lens),
                                          **canonical)
    train_sampler = VariableLengthBatchSampler(train_ds, batch_size=bs, num_replicas=world_size, rank=rank,
                                               drop_last=True)
    val_sampler = VariableLengthBatchSampler(val_ds, batch_size=bs, num_replicas=world_size, rank=rank, drop_last=False)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_sampler=train_sampler, num_workers=nw,
                                               worker_init_fn=worker_init_fn, collate_fn=SequenceCollator(),
                                               pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_sampler=val_sampler, num_workers=nw,
                                             collate_fn=SequenceCollator(), pin_memory=True)

    val_ds_re10k = CanonicalAlignedImageDataset(
        RE10KChunkDatasetImage(cfg.train.re10k_data_dpath, split="test", seq_lens=seq_lens), **canonical)
    val_sampler_re10k = VariableLengthBatchSampler(val_ds_re10k, batch_size=bs, num_replicas=world_size,
                                                   rank=rank, drop_last=False)
    val_loader_re10k = torch.utils.data.DataLoader(val_ds_re10k, batch_sampler=val_sampler_re10k, num_workers=nw,
                                                   collate_fn=SequenceCollator(), pin_memory=True)
    return train_loader, val_loader, train_sampler, val_loader_re10k
