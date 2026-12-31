"""Subsample the ScanNet++ DSLR sequences to at most 150 equidistant frames.

For every scene of the ``nvs_sem_train`` and ``nvs_sem_val`` splits this writes

    <output_dir>/<scene>/color/frame_XXXX.jpg      undistorted DSLR frame
    <output_dir>/<scene>/pose/frame_XXXX.txt       camera-to-world (OpenCV convention)
    <output_dir>/<scene>/intrinsic/intrinsic_color.txt, intrinsic_depth.txt   (4x4, identical)
    <output_dir>/<scene>/depth/frame_XXXX.png      GT depth in mm, if the scene has it

and copies ``splits/``. Frame indices in the evaluation splits refer to these frames. Depth
is taken from ``data/<scene>/dslr/render_depth_undistorted/<frame>.png`` (rendered for the
validation scenes), for the same frames as the colour images.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

N_FRAMES = 150


def frame_indices(n_frames: int, n_samples: int = N_FRAMES) -> list:
    """Equidistant frame selection (all frames if the sequence is not longer)."""
    if n_samples >= n_frames:
        return list(range(n_frames))
    return np.linspace(0, n_frames - 1, n_samples).astype(int).tolist()


def load_camera(scene_path: Path, color_paths: list):
    """4x4 intrinsics and per-frame camera-to-world poses from the undistorted nerfstudio file."""
    with open(scene_path / "dslr" / "nerfstudio" / "transforms_undistorted.json") as f:
        cam = json.load(f)
    K = np.array([[cam["fl_x"], 0, cam["cx"], 0], [0, cam["fl_y"], cam["cy"], 0], [0, 0, 1, 0], [0, 0, 0, 1]])

    poses = {fr["file_path"]: fr["transform_matrix"] for fr in cam["frames"] + cam.get("test_frames", [])}
    missing = [p.name for p in color_paths if p.name not in poses]
    if missing:
        raise ValueError(f"{scene_path.name}: no pose for {missing[:3]}")
    c2w = np.array([poses[p.name] for p in color_paths])

    # nerfstudio (OpenGL) -> OpenCV camera axes: flip y and z
    flip = np.eye(4)
    flip[1, 1] = flip[2, 2] = np.cos(np.pi)
    flip[1, 2], flip[2, 1] = -np.sin(np.pi), np.sin(np.pi)
    return K, c2w @ flip


def subsample_scene(scene_path: Path, out: Path) -> None:
    color_paths = sorted((scene_path / "dslr" / "resized_undistorted_images").glob("*.JPG"))
    depth_dir = scene_path / "dslr" / "render_depth_undistorted"
    has_depth = depth_dir.is_dir() and any(depth_dir.glob("*.png"))
    if has_depth:
        missing = [p.name for p in color_paths if not (depth_dir / f"{p.stem}.png").is_file()]
        if missing:
            raise ValueError(f"{scene_path.name}: no depth map for {missing[:3]}")
    K, c2w = load_camera(scene_path, color_paths)
    indices = frame_indices(len(color_paths))
    print(f"{scene_path.name}: {len(indices)} of {len(color_paths)} frames"
          f"{' (with depth)' if has_depth else ''}")

    for sub in ("color", "pose", "intrinsic") + (("depth",) if has_depth else ()):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for i, idx in enumerate(indices):
        shutil.copy(color_paths[idx], out / "color" / f"frame_{i:04d}.jpg")
        np.savetxt(out / "pose" / f"frame_{i:04d}.txt", c2w[idx], fmt="%.6f")
        if has_depth:
            shutil.copy(depth_dir / f"{color_paths[idx].stem}.png", out / "depth" / f"frame_{i:04d}.png")
    np.savetxt(out / "intrinsic" / "intrinsic_color.txt", K, fmt="%.6f")
    np.savetxt(out / "intrinsic" / "intrinsic_depth.txt", K, fmt="%.6f")


def main(input_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(input_dir / "splits", output_dir / "splits", dirs_exist_ok=True)
    scene_ids = []
    for split in ("nvs_sem_train", "nvs_sem_val"):
        scene_ids += (input_dir / "splits" / f"{split}.txt").read_text().splitlines()
    for scene_id in scene_ids:
        scene_path = input_dir / "data" / scene_id
        if not scene_path.is_dir():
            print(f"{scene_id}: not downloaded, skipping")
            continue
        subsample_scene(scene_path, output_dir / scene_id)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_dir", required=True, help="ScanNet++ release root (holds data/ and splits/)")
    ap.add_argument("--output_dir", required=True, help="destination for the subsampled scenes")
    args = ap.parse_args()
    main(Path(args.input_dir), Path(args.output_dir))
