#!/usr/bin/env python3
"""Subsample RealEstate10K ``.torch`` shards and convert their poses (the training format).

Input: ``<input_dir>/<split>/*.torch``, the shards of the preprocessed release used by
pixelSplat. Every shard is a list of clips, each a dictionary with ``images`` (one uint8 tensor
of JPEG bytes per frame), ``cameras`` ((N, 18): normalised ``[fx, fy, cx, cy]``, two unused
values, world-to-camera ``[:3, :4]`` flattened) and further fields (``key``, ``url``,
``timestamps``).

Output: one shard per input shard, ``<output_dir>/<split>/<name>.torch``, with the clips that
have more than ``--min_frames`` frames, subsampled to at most ``--max_frames`` equidistant
frames. ``cameras`` then holds camera-to-world instead of world-to-camera matrices; every other
per-frame field is subsampled with the same indices and the remaining fields are copied.
"""

import argparse
import io
import logging
import sys
import time
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


def equidistant_indices(total_frames: int, max_frames: int) -> np.ndarray:
    if max_frames <= 0 or total_frames <= max_frames:
        return np.arange(total_frames, dtype=int)
    return np.linspace(0, total_frames - 1, num=max_frames, dtype=int)


def convert_poses(poses: torch.Tensor, width: int, height: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """(N, 18) camera vectors with world-to-camera -> camera-to-world (N, 4, 4), pixel-space K (N, 3, 3)."""
    b = poses.shape[0]

    intrinsics = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(b, 1, 1)
    fx, fy, cx, cy = poses[:, :4].T
    intrinsics[:, 0, 0] = width * fx
    intrinsics[:, 1, 1] = height * fy
    intrinsics[:, 0, 2] = width * cx
    intrinsics[:, 1, 2] = height * cy

    w2c = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(b, 1, 1)
    w2c[:, :3, :4] = poses[:, 6:].reshape(b, 3, 4)
    c2w = torch.linalg.inv(w2c)

    return c2w, intrinsics


def encode_cameras_as_c2w(
    c2w: torch.Tensor,
    intrinsics: torch.Tensor,
    width: int,
    height: int,
    unused_cols_4_5: torch.Tensor,
) -> torch.Tensor:
    """Pack camera-to-world matrices and normalised intrinsics into (N, 18) camera vectors."""
    fx = intrinsics[:, 0, 0] / float(width)
    fy = intrinsics[:, 1, 1] / float(height)
    cx = intrinsics[:, 0, 2] / float(width)
    cy = intrinsics[:, 1, 2] / float(height)

    packed = torch.empty((c2w.shape[0], 18), dtype=torch.float32)
    packed[:, 0] = fx
    packed[:, 1] = fy
    packed[:, 2] = cx
    packed[:, 3] = cy
    packed[:, 4:6] = unused_cols_4_5.to(dtype=torch.float32)
    packed[:, 6:] = c2w[:, :3, :4].reshape(c2w.shape[0], 12)
    return packed


def _slice_frame_aligned(value: Any, selected_idx: np.ndarray, total_frames: int) -> Any:
    """Subsample ``value`` if it has one entry per frame, otherwise return it unchanged."""
    if isinstance(value, torch.Tensor):
        if value.ndim >= 1 and value.shape[0] == total_frames:
            return value[torch.as_tensor(selected_idx, dtype=torch.long)]
        return value

    if isinstance(value, list):
        if len(value) == total_frames:
            return [value[i] for i in selected_idx]
        return value

    return value


def _write_torch_atomic(obj: Any, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f"{output_path.name}.tmp")
    torch.save(obj, tmp_path)
    tmp_path.replace(output_path)


def process_clip(clip: dict, min_frames: int, max_frames: int) -> Tuple[str, dict, int, int]:
    """Returns ``(status, converted clip, frames written, frames read)``."""
    total_frames = len(clip["images"])
    if total_frames != clip["cameras"].shape[0]:
        raise ValueError(f"clip {clip['key']}: {total_frames} images but {clip['cameras'].shape[0]} cameras")
    if total_frames <= min_frames:
        return "skipped_short", {}, 0, total_frames

    selected_idx = equidistant_indices(total_frames, max_frames)
    selected_frames = int(len(selected_idx))

    width, height = Image.open(io.BytesIO(clip["images"][0].numpy().tobytes())).size
    original_cameras = torch.as_tensor(clip["cameras"], dtype=torch.float32)
    selected_cameras = original_cameras[torch.as_tensor(selected_idx, dtype=torch.long)]

    c2w_matrices, intrinsics = convert_poses(selected_cameras, width=width, height=height)
    converted_cameras = encode_cameras_as_c2w(
        c2w_matrices,
        intrinsics,
        width=width,
        height=height,
        unused_cols_4_5=selected_cameras[:, 4:6],
    )

    output_clip = {}
    for key, value in clip.items():
        if key == "cameras":
            output_clip[key] = converted_cameras
        else:
            output_clip[key] = _slice_frame_aligned(value, selected_idx, total_frames)

    return "processed", output_clip, selected_frames, total_frames


def process_shard(
    input_path: Path,
    output_path: Path,
    min_frames: int,
    max_frames: int,
    skip_existing: bool,
) -> dict:
    stats = {
        "processed": 0,
        "skipped_short": 0,
        "skipped_existing": 0,
        "frames_in": 0,
        "frames_out": 0,
    }

    if skip_existing and output_path.exists():
        stats["skipped_existing"] += 1
        return stats

    out_clips: List[dict] = []
    for clip in torch.load(input_path, map_location="cpu"):
        status, out_clip, n_out, n_in = process_clip(clip, min_frames=min_frames, max_frames=max_frames)
        stats[status] += 1
        stats["frames_in"] += n_in
        stats["frames_out"] += n_out
        if status == "processed":
            out_clips.append(out_clip)

    _write_torch_atomic(out_clips, output_path)
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Subsample RealEstate10K shards and convert their poses to camera-to-world"
    )
    parser.add_argument("--input_dir", required=True, help="Directory with <split>/*.torch")
    parser.add_argument("--output_dir", required=True, help="Output directory; shards go to <output_dir>/<split>/")
    parser.add_argument("--split", choices=["train", "test", "both"], default="test")
    parser.add_argument(
        "--min_frames",
        type=int,
        default=50,
        help="Keep clips with more than this number of frames",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=150,
        help="Maximum frames per clip (equidistant subsampling)",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip shards already present in output",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    if not input_dir.is_dir():
        print(f"Error: {input_dir} does not exist", file=sys.stderr)
        return 1
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = output_dir / f"conversion_chunks_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(str(log_file)), logging.StreamHandler()],
        force=True,
    )
    logger = logging.getLogger()

    logger.info("Starting shard conversion | input: %s | output: %s", input_dir, output_dir)
    splits = ["train", "test"] if args.split == "both" else [args.split]
    errors = 0

    for split in splits:
        split_dir = input_dir / split
        if not split_dir.is_dir():
            logger.error("%s not found", split_dir)
            errors += 1
            continue

        shard_paths = sorted(split_dir.glob("*.torch"))
        logger.info("Processing split '%s': %d shards", split, len(shard_paths))

        split_stats = {
            "processed": 0,
            "skipped_short": 0,
            "skipped_existing": 0,
            "frames_in": 0,
            "frames_out": 0,
            "errors": 0,
        }

        for shard_path in tqdm(shard_paths, desc=f"{split.upper()}", unit="shard"):
            try:
                shard_stats = process_shard(
                    input_path=shard_path,
                    output_path=output_dir / split / shard_path.name,
                    min_frames=args.min_frames,
                    max_frames=args.max_frames,
                    skip_existing=args.skip_existing,
                )
                for key, value in shard_stats.items():
                    split_stats[key] += value
            except Exception:
                split_stats["errors"] += 1
                logger.exception("Failed shard %s", shard_path.name)

        logger.info(
            "Finished %s | processed clips: %d | skipped_short: %d | skipped_existing_shards: %d | frames in/out: %d/%d | shard errors: %d",
            split,
            split_stats["processed"],
            split_stats["skipped_short"],
            split_stats["skipped_existing"],
            split_stats["frames_in"],
            split_stats["frames_out"],
            split_stats["errors"],
        )
        errors += split_stats["errors"]

    logger.info("Conversion completed with %d error(s). Log: %s", errors, log_file)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
