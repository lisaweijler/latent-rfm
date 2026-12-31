"""Batch collation shared by the training and evaluation loaders."""

from typing import Dict, List, Mapping

import torch
from torch.nn.utils.rnn import pad_sequence


class SequenceCollator:
    """Collate a list of sample dictionaries.

    Tensors are padded along their first dimension to the longest of the batch and returned
    as ``(padded, padding_mask)``, with ``padding_mask`` of shape (B, max_len) and True at the
    padded positions. Floats and ints become tensors, strings stay a list.
    """

    def __call__(self, batch: List[Dict]) -> Dict:
        # with several processes and drop_last=False a rank can receive an empty batch
        if not batch:
            return None
        elem = batch[0]

        if isinstance(elem, torch.Tensor):
            padded_batch = pad_sequence(batch, batch_first=True)
            lengths = torch.tensor([x.shape[0] for x in batch])
            padding_mask = torch.arange(padded_batch.shape[1])[None, :] >= lengths[:, None]
            return padded_batch, padding_mask
        if isinstance(elem, float):
            return torch.tensor(batch, dtype=torch.float)
        if isinstance(elem, int):
            return torch.tensor(batch)
        if isinstance(elem, str):
            return batch
        if isinstance(elem, Mapping):
            return {key: self([data[key] for data in batch]) for key in elem}

        raise TypeError(f"DataLoader found invalid type: '{type(elem)}'")
