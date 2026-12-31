#!/usr/bin/env python3
"""Convert RealEstate10K ``.torch`` shards into one folder per clip (the evaluation format).

Input: ``<input_dir>/<split>/*.torch``, the shards of the preprocessed release used by
pixelSplat. Every shard is a list of clips, each a dictionary with ``key`` (clip id), ``images``
(one uint8 tensor of JPEG bytes per frame) and ``cameras`` ((N, 18): normalised
``[fx, fy, cx, cy]``, two unused values, world-to-camera ``[:3, :4]`` flattened).

Output, for every clip with more than ``--min_frames`` frames, subsampled to at most
``--max_frames`` equidistant frames::

    <output_dir>/<split>/<clip id>/color/frame_XXXX.jpg             original JPEG bytes
    <output_dir>/<split>/<clip id>/pose/frame_XXXX.txt              camera-to-world, 4x4
    <output_dir>/<split>/<clip id>/intrinsic/intrinsic_depth.txt    4x4, in pixels, of the first frame
"""

import argparse
import io
import logging
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import PIL.Image as Image
import torch
from einops import rearrange, repeat
from tqdm import tqdm


def convert_poses(poses: torch.Tensor, width: int, height: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """(N, 18) camera vectors -> camera-to-world (N, 4, 4) and pixel-space K (N, 3, 3)."""
    b = poses.shape[0]

    intrinsics = repeat(torch.eye(3, dtype=torch.float32), "h w -> b h w", b=b).clone()
    fx, fy, cx, cy = poses[:, :4].T
    intrinsics[:, 0, 0] = width * fx
    intrinsics[:, 1, 1] = height * fy
    intrinsics[:, 0, 2] = width * cx
    intrinsics[:, 1, 2] = height * cy

    w2c = repeat(torch.eye(4, dtype=torch.float32), "h w -> b h w", b=b).clone()
    w2c[:, :3] = rearrange(poses[:, 6:], "b (h w) -> b h w", h=3, w=4)
    return w2c.inverse(), intrinsics


def save_matrix_4x4(matrix: torch.Tensor, output_path: Path) -> None:
    if matrix.shape == (3, 3):
        matrix_4x4 = torch.eye(4, dtype=torch.float32)
        matrix_4x4[:3, :3] = matrix
        matrix = matrix_4x4
    np.savetxt(output_path, matrix.numpy(), fmt='%.6f')


def clip_already_processed(clip_dir: Path, num_frames: int) -> bool:
    color_dir = clip_dir / "color"
    intrinsic_file = clip_dir / "intrinsic" / "intrinsic_depth.txt"
    pose_dir = clip_dir / "pose"

    if not (color_dir.exists() and pose_dir.exists() and intrinsic_file.exists()):
        return False

    color_count = len(list(color_dir.glob("frame_*.jpg")))
    pose_count = len(list(pose_dir.glob("frame_*.txt")))
    return color_count == num_frames and pose_count == num_frames


def equidistant_indices(total_frames: int, max_frames: int) -> np.ndarray:
    if max_frames <= 0 or total_frames <= max_frames:
        return np.arange(total_frames, dtype=int)
    return np.linspace(0, total_frames - 1, num=max_frames, dtype=int)


def process_clip(clip: dict, clip_dir: Path, min_frames: int, max_frames: int, skip_existing: bool) -> Tuple[str, int]:
    cameras = clip['cameras']
    images = clip['images']
    num_frames = len(images)

    if num_frames <= min_frames:
        return "skipped_short", 0

    selected_idx = equidistant_indices(num_frames, max_frames)
    selected_frames = len(selected_idx)

    if skip_existing and clip_already_processed(clip_dir, selected_frames):
        return "skipped_existing", 0

    # the images are JPEG bytes and written as they are
    images = [images[i].numpy().tobytes() for i in selected_idx]
    cameras = cameras[selected_idx]

    width, height = Image.open(io.BytesIO(images[0])).size
    c2w_matrices, intrinsics = convert_poses(cameras, width, height)

    for sub in ("color", "intrinsic", "pose"):
        (clip_dir / sub).mkdir(parents=True, exist_ok=True)

    for i, image in enumerate(images):
        (clip_dir / "color" / f"frame_{i:04d}.jpg").write_bytes(image)
        save_matrix_4x4(c2w_matrices[i], clip_dir / "pose" / f"frame_{i:04d}.txt")

    save_matrix_4x4(intrinsics[0], clip_dir / "intrinsic" / "intrinsic_depth.txt")

    return "processed", selected_frames


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert RealEstate10K shards into one folder per clip")
    parser.add_argument("--input_dir", required=True, help="Directory with <split>/*.torch")
    parser.add_argument("--output_dir", required=True, help="Output directory; clips go to <output_dir>/<split>/")
    parser.add_argument("--split", choices=["train", "test", "both"], default="test")
    parser.add_argument("--min_frames", type=int, default=50, help="Keep only clips with more than this number of frames")
    parser.add_argument("--max_frames", type=int, default=150, help="Maximum frames per clip; equidistant subsampling")
    parser.add_argument("--skip_existing", action="store_true", help="Skip clips that are already fully processed")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    if not input_dir.is_dir():
        print(f"Error: {input_dir} does not exist", file=sys.stderr)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / f"conversion_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(str(log_file)),
            logging.StreamHandler()
        ],
        force=True
    )
    logger = logging.getLogger()
    logger.info(f"Starting conversion | input: {input_dir} | output: {output_dir}")

    splits = ["train", "test"] if args.split == "both" else [args.split]
    errors = 0

    for split in splits:
        split_dir = input_dir / split
        if not split_dir.is_dir():
            logger.error(f"{split_dir} not found")
            errors += 1
            continue

        torch_files = sorted(split_dir.glob("*.torch"))
        logger.info(f"Processing {split}: {len(torch_files)} files")

        counts = {"processed": 0, "skipped_short": 0, "skipped_existing": 0}
        written_frames = 0

        for torch_file in tqdm(torch_files, desc=f"{split.upper()}", unit="file"):
            try:
                for clip in torch.load(torch_file, map_location='cpu'):
                    status, n_frames = process_clip(
                        clip,
                        output_dir / split / clip['key'],
                        min_frames=args.min_frames,
                        max_frames=args.max_frames,
                        skip_existing=args.skip_existing,
                    )
                    counts[status] += 1
                    written_frames += n_frames
            except Exception:
                errors += 1
                logger.exception(f"Failed shard {torch_file.name}")

        logger.info(f"Finished {split}: {counts['processed']} processed, {counts['skipped_short']} short, "
                    f"{counts['skipped_existing']} existing | {written_frames} frames written")

    logger.info(f"Conversion completed with {errors} error(s). Log: {log_file}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
