"""RealEstate10K training / validation dataset, read from ``.torch`` shards.

Reads the output of ``preprocess/convert_re10k_to_chunks.py``::

    <scene_dir>/train/*.torch
    <scene_dir>/test/*.torch

Every shard is a list of clips; a clip is a dictionary with

* ``key``: the clip id,
* ``images``: a list of N uint8 tensors, each holding the bytes of one JPEG,
* ``cameras``: (N, 18) float32, per frame ``[fx, fy, cx, cy]`` normalised by the image width /
  height, two unused values and the camera-to-world matrix ``[:3, :4]`` flattened row by row.

The list of all frames is built by reading every shard once and is cached in
``<scene_dir>/<split>/.re10k_chunk_index_cache.pt``; the cache is rebuilt when the shards change.
"""

import hashlib
import io
import json
import logging
import os
import random
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Tuple, Union

import torch
import torch.distributed as dist
from PIL import Image
from vggt.utils.load_fn import load_and_preprocess_images

from latent_rfm.data.common import crop_intrinsics

LOGGER = logging.getLogger(__name__)

#: Validation (``split="test"``) uses the first clips of the test split, sorted by clip id.
_N_VAL_CLIPS = 50
#: Shards kept in memory per data-loader worker.
_MAX_OPEN_SHARDS = 2


def decode_cameras(cameras: torch.Tensor, width: int, height: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """(N, 18) camera vectors -> camera-to-world (N, 4, 4) and pixel-space K (N, 3, 3)."""
    camera_tensor = torch.as_tensor(cameras, dtype=torch.float32)
    n = camera_tensor.shape[0]

    intrinsics = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(n, 1, 1)
    fx, fy, cx, cy = camera_tensor[:, :4].T
    intrinsics[:, 0, 0] = float(width) * fx
    intrinsics[:, 1, 1] = float(height) * fy
    intrinsics[:, 0, 2] = float(width) * cx
    intrinsics[:, 1, 2] = float(height) * cy

    c2w = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(n, 1, 1)
    c2w[:, :3, :4] = camera_tensor[:, 6:].reshape(n, 3, 4)
    return c2w, intrinsics


class RE10KChunkDatasetImage(torch.utils.data.Dataset):
    """Sequences of ``seq_len`` frames of one clip.

    Every frame of every clip is the anchor (first frame) of one sample per sequence length;
    the other ``seq_len - 1`` frames are drawn at random from the same clip. The flat index
    is ``anchor + len_idx * n_anchors`` with ``seq_len = seq_lens[len_idx]`` (see
    ``VariableLengthBatchSampler``).

    Output per sample::

        processed_images: (S, 3, H, W)   VGGT-preprocessed, width 518
        poses_c2w:        (S, 4, 4) float64
        scene:            clip id
        sequence_idx:     (S,) frame indices within the clip
        K:                (3, 3) float32, intrinsics of the preprocessed anchor frame
    """

    _INDEX_CACHE_VERSION = 5
    _INDEX_CACHE_FILENAME = ".re10k_chunk_index_cache.pt"
    _INDEX_CACHE_LOCK_TIMEOUT_S = 900.0
    _INDEX_CACHE_LOCK_STALE_S = 3600.0
    _INDEX_CACHE_LOCK_POLL_S = 0.25

    def __init__(self, scene_dir: Union[str, Path], split: str, seq_lens: List[int]):
        if split not in {"train", "test"}:
            raise ValueError(f"Dataset split '{split}' not supported. Use 'train' or 'test'.")
        self.split = split
        self.seq_lens = seq_lens

        self.split_dir = Path(scene_dir) / split
        if not self.split_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {self.split_dir}")
        self.shard_paths: List[Path] = sorted(self.split_dir.glob("*.torch"))
        if not self.shard_paths:
            raise FileNotFoundError(f"No .torch shards found under: {self.split_dir}")

        # (shard_idx, clip_idx, frame_idx, clip id) of every frame of every clip
        self._frame_index: List[Tuple[int, int, int, str]] = []
        self._shard_cache: "OrderedDict[int, List[dict]]" = OrderedDict()
        self._load_or_build_index()

    # ------------------------------------------------------------------ frame index and its cache
    def _cache_fingerprint(self) -> str:
        shard_meta: List[Tuple[str, int, int]] = []
        for shard_path in self.shard_paths:
            stat = shard_path.stat()
            shard_meta.append((shard_path.name, int(stat.st_size), int(stat.st_mtime_ns)))

        payload = {
            "version": self._INDEX_CACHE_VERSION,
            "split_dir": str(self.split_dir.resolve()),
            "split": self.split,
            "max_test_scenes": _N_VAL_CLIPS if self.split == "test" else None,
            "shards": shard_meta,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _load_cached_index(self, cache_path: Path, fingerprint: str) -> bool:
        if not cache_path.is_file():
            return False
        try:
            payload = torch.load(cache_path, map_location="cpu")
        except Exception as exc:
            LOGGER.warning("Failed to read RE10K index cache %s (%s). Rebuilding index.", cache_path, exc)
            return False
        if (
            not isinstance(payload, dict)
            or payload.get("version") != self._INDEX_CACHE_VERSION
            or payload.get("fingerprint") != fingerprint
            or not isinstance(payload.get("frame_index"), list)
        ):
            return False

        self._frame_index = payload["frame_index"]
        LOGGER.info("Loaded RE10K index cache from %s (%d frames).", cache_path, len(self._frame_index))
        return True

    def _save_cached_index(self, cache_path: Path, fingerprint: str) -> None:
        payload = {
            "version": self._INDEX_CACHE_VERSION,
            "fingerprint": fingerprint,
            "frame_index": self._frame_index,
        }
        temp_path = cache_path.with_name(f"{cache_path.name}.tmp.{os.getpid()}.{time.time_ns()}")
        torch.save(payload, temp_path)
        os.replace(temp_path, cache_path)

    def _acquire_cache_lock(self, lock_path: Path) -> int:
        start = time.monotonic()
        while True:
            try:
                fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"pid={os.getpid()} started_ns={time.time_ns()}\n".encode("ascii"))
                return fd
            except FileExistsError:
                try:
                    if time.time() - lock_path.stat().st_mtime > self._INDEX_CACHE_LOCK_STALE_S:
                        lock_path.unlink(missing_ok=True)
                        continue
                except FileNotFoundError:
                    continue
                if time.monotonic() - start > self._INDEX_CACHE_LOCK_TIMEOUT_S:
                    raise TimeoutError(f"Timeout waiting for RE10K index cache lock: {lock_path}")
                time.sleep(self._INDEX_CACHE_LOCK_POLL_S)

    def _build_and_cache_index(self, cache_path: Path, fingerprint: str) -> None:
        lock_path = cache_path.with_name(f"{cache_path.name}.lock")
        lock_fd = self._acquire_cache_lock(lock_path)
        try:
            # another process may have written the cache while this one waited for the lock
            if self._load_cached_index(cache_path, fingerprint):
                return
            self._build_index()
            self._save_cached_index(cache_path, fingerprint)
            LOGGER.info("Wrote RE10K index cache to %s (%d frames).", cache_path, len(self._frame_index))
        finally:
            try:
                os.close(lock_fd)
            finally:
                lock_path.unlink(missing_ok=True)

    def _load_or_build_index(self) -> None:
        cache_path = self.split_dir / self._INDEX_CACHE_FILENAME
        fingerprint = self._cache_fingerprint()

        if dist.is_available() and dist.is_initialized():
            # rank 0 builds the cache, the other ranks wait for it
            rank = dist.get_rank()
            if rank == 0 and not self._load_cached_index(cache_path, fingerprint):
                self._build_and_cache_index(cache_path, fingerprint)
            dist.barrier()
            if rank != 0 and not self._load_cached_index(cache_path, fingerprint):
                LOGGER.warning("Rank %d could not load the RE10K index cache; building the index locally.", rank)
                self._build_index()
            return

        if not self._load_cached_index(cache_path, fingerprint):
            self._build_and_cache_index(cache_path, fingerprint)

    def _build_index(self) -> None:
        LOGGER.info("Building the RE10K frame index from %d shards under %s.", len(self.shard_paths), self.split_dir)
        start_t = time.perf_counter()
        log_every = max(1, len(self.shard_paths) // 20)

        clips: List[Tuple[int, int, int, str]] = []  # (shard_idx, clip_idx, n_frames, clip id)
        for shard_idx, shard_path in enumerate(self.shard_paths):
            for clip_idx, clip in enumerate(torch.load(shard_path, map_location="cpu")):
                clips.append((shard_idx, clip_idx, len(clip["images"]), clip["key"]))
            if (shard_idx + 1) % log_every == 0:
                LOGGER.info("RE10K index: shard %d/%d, %.1fs elapsed.", shard_idx + 1, len(self.shard_paths),
                            time.perf_counter() - start_t)

        if self.split == "test":
            kept = set(sorted({key for _, _, _, key in clips})[:_N_VAL_CLIPS])
            clips = [clip for clip in clips if clip[3] in kept]

        self._frame_index = [
            (shard_idx, clip_idx, frame_idx, key)
            for shard_idx, clip_idx, n_frames, key in clips
            for frame_idx in range(n_frames)
        ]
        LOGGER.info("Built the RE10K frame index in %.1fs (%d clips, %d frames).",
                    time.perf_counter() - start_t, len(clips), len(self._frame_index))

    # ------------------------------------------------------------------ samples
    def _load_shard(self, shard_idx: int) -> List[dict]:
        if shard_idx in self._shard_cache:
            self._shard_cache.move_to_end(shard_idx)
            return self._shard_cache[shard_idx]

        clips = torch.load(self.shard_paths[shard_idx], map_location="cpu")
        self._shard_cache[shard_idx] = clips
        while len(self._shard_cache) > _MAX_OPEN_SHARDS:
            self._shard_cache.popitem(last=False)
        return clips

    def __len__(self) -> int:
        return len(self._frame_index) * len(self.seq_lens)

    def __getitem__(self, idx: int) -> Dict:
        n = len(self._frame_index)
        shard_idx, clip_idx, anchor_idx, key = self._frame_index[idx % n]
        seq_len = self.seq_lens[idx // n]
        clip = self._load_shard(shard_idx)[clip_idx]

        other_indices = [i for i in range(len(clip["images"])) if i != anchor_idx]
        selected = [anchor_idx] + random.sample(other_indices, seq_len - 1)

        jpegs = [clip["images"][i].numpy().tobytes() for i in selected]
        processed_images = load_and_preprocess_images([io.BytesIO(b) for b in jpegs])
        width, height = Image.open(io.BytesIO(jpegs[0])).size

        poses_c2w_all, intrinsics_all = decode_cameras(clip["cameras"], width=width, height=height)
        selected_tensor = torch.as_tensor(selected, dtype=torch.long)
        K_adj = crop_intrinsics(intrinsics_all[selected_tensor[0]].numpy(), (height, width))

        return {
            "processed_images": processed_images,
            "poses_c2w": poses_c2w_all[selected_tensor].to(dtype=torch.float64),
            "scene": key,
            "sequence_idx": selected_tensor,
            "K": torch.tensor(K_adj),
        }
