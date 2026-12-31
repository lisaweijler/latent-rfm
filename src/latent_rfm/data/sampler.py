"""Batch sampler for training with a variable number of views per batch."""

import random

import torch


class VariableLengthBatchSampler(torch.utils.data.Sampler):
    """Yields batches in which every sample has the same sequence length; the length is drawn
    uniformly from ``dataset.seq_lens`` for each batch.

    The dataset must have ``len(dataset) == n_anchors * len(dataset.seq_lens)`` and decode a
    flat index as ``anchor = idx % n_anchors``, ``seq_len = seq_lens[idx // n_anchors]``.

    With several processes, pass ``num_replicas`` and ``rank``: the anchors are shuffled with
    the same seed on every rank and cut into global batches of ``batch_size * num_replicas``
    samples sharing one sequence length, of which each rank takes its own slice. Call
    ``set_epoch`` at the start of every epoch to get a new order.
    """

    def __init__(self, dataset, batch_size: int, num_replicas: int = 1, rank: int = 0,
                 drop_last: bool = True, seed: int = 0):
        if not dataset.seq_lens:
            raise ValueError("VariableLengthBatchSampler requires a dataset with `seq_lens`.")
        if rank >= num_replicas:
            raise ValueError(f"rank ({rank}) must be < num_replicas ({num_replicas})")

        self.seq_lens = dataset.seq_lens
        self.batch_size = batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0
        self._n = len(dataset) // len(self.seq_lens)  # number of anchor frames

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _global_batches(self):
        """``(rank, indices)`` of every batch of every rank, in order."""
        rng = random.Random(self.seed + self.epoch)

        anchors = list(range(self._n))
        rng.shuffle(anchors)

        global_batch_size = self.batch_size * self.num_replicas
        chunks = [anchors[i : i + global_batch_size] for i in range(0, len(anchors), global_batch_size)]
        if chunks and self.drop_last and len(chunks[-1]) < global_batch_size:
            chunks = chunks[:-1]

        batches = []
        for chunk in chunks:
            len_idx = rng.randrange(len(self.seq_lens))
            encoded = [anchor + len_idx * self._n for anchor in chunk]
            for r in range(self.num_replicas):
                start = r * self.batch_size
                batches.append((r, encoded[start : start + self.batch_size]))
        return batches

    def __iter__(self):
        for rank, batch in self._global_batches():
            if rank == self.rank:
                yield batch

    def __len__(self) -> int:
        global_batch_size = self.batch_size * self.num_replicas
        n_global = self._n // global_batch_size
        if not self.drop_last and self._n % global_batch_size:
            n_global += 1
        return n_global
