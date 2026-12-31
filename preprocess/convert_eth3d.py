#!/usr/bin/env python3
"""Export the ETH3D high-resolution multi-view scenes into one folder per scene.

Input, per scene (official ETH3D archives)::

    <input_root>/<scene>/dslr_calibration_jpg/{cameras,images}.txt     original (distorted) cameras, poses
    <input_root>/<scene>/ground_truth_depth/dslr_images/<image name>   depth of the original images (float32)
    <undistorted_reference_root>/<scene>/dslr_calibration_undistorted/{cameras,images}.txt   pinhole cameras
    <undistorted_reference_root>/<scene>/images/dslr_images_undistorted/<image name>         undistorted JPEGs

Output, with the frames numbered in the order of their image names::

    <output_root>/<split>/<scene>/color/frame_XXXX.jpg     the official undistorted image, copied
    <output_root>/<split>/<scene>/depth/frame_XXXX.png     depth in mm (uint16, 0 = invalid), remapped
                                                           to the undistorted pinhole camera
    <output_root>/<split>/<scene>/pose/frame_XXXX.txt      camera-to-world, 4x4
    <output_root>/<split>/<scene>/intrinsic/intrinsic_color_frame_XXXX.txt,
                                            intrinsic_depth_frame_XXXX.txt   4x4, pinhole camera (identical)
    <output_root>/<split>/<scene>/metadata.json            frame number -> ETH3D image name
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
import torch


@dataclass(frozen=True)
class ColmapCamera:
    camera_id: int
    model: str
    width: int
    height: int
    params: Tuple[float, ...]


@dataclass(frozen=True)
class ColmapImage:
    image_id: int
    qw: float
    qx: float
    qy: float
    qz: float
    tx: float
    ty: float
    tz: float
    camera_id: int
    name: str


def quaternion_to_rotation_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    if quaternion.ndim == 1:
        quaternion = quaternion.unsqueeze(0)
    if quaternion.ndim != 2 or quaternion.shape[1] != 4:
        raise ValueError(
            f"Expected quaternion tensor with shape (N, 4), got {tuple(quaternion.shape)}"
        )

    quaternion = quaternion.to(dtype=torch.float32)
    quaternion = quaternion / quaternion.norm(dim=1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = quaternion.unbind(dim=1)

    ww = w * w
    xx = x * x
    yy = y * y
    zz = z * z
    wx = w * x
    wy = w * y
    wz = w * z
    xy = x * y
    xz = x * z
    yz = y * z

    rotation = torch.empty((quaternion.shape[0], 3, 3), dtype=torch.float32)
    rotation[:, 0, 0] = ww + xx - yy - zz
    rotation[:, 0, 1] = 2.0 * (xy - wz)
    rotation[:, 0, 2] = 2.0 * (xz + wy)
    rotation[:, 1, 0] = 2.0 * (xy + wz)
    rotation[:, 1, 1] = ww - xx + yy - zz
    rotation[:, 1, 2] = 2.0 * (yz - wx)
    rotation[:, 2, 0] = 2.0 * (xz - wy)
    rotation[:, 2, 1] = 2.0 * (yz + wx)
    rotation[:, 2, 2] = ww - xx - yy + zz
    return rotation


def parse_colmap_cameras(cameras_path: Path) -> Dict[int, ColmapCamera]:
    cameras: Dict[int, ColmapCamera] = {}
    for line in cameras_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 5:
            raise ValueError(f"Malformed COLMAP camera line: {line!r}")
        camera_id = int(fields[0])
        cameras[camera_id] = ColmapCamera(
            camera_id=camera_id,
            model=fields[1],
            width=int(fields[2]),
            height=int(fields[3]),
            params=tuple(float(value) for value in fields[4:]),
        )
    if not cameras:
        raise ValueError(f"No cameras found in {cameras_path}")
    return cameras


def parse_colmap_images(images_path: Path) -> List[ColmapImage]:
    """The images of a COLMAP ``images.txt``, sorted by name."""
    lines = [line.strip() for line in images_path.read_text().splitlines()]
    payload_lines = [line for line in lines if line and not line.startswith("#")]
    if len(payload_lines) % 2 != 0:
        raise ValueError(
            f"Expected an even number of payload lines in {images_path}, got {len(payload_lines)}"
        )

    images: List[ColmapImage] = []
    for idx in range(0, len(payload_lines), 2):
        fields = payload_lines[idx].split()
        if len(fields) < 10:
            raise ValueError(f"Malformed COLMAP image line: {payload_lines[idx]!r}")
        images.append(
            ColmapImage(
                image_id=int(fields[0]),
                qw=float(fields[1]),
                qx=float(fields[2]),
                qy=float(fields[3]),
                qz=float(fields[4]),
                tx=float(fields[5]),
                ty=float(fields[6]),
                tz=float(fields[7]),
                camera_id=int(fields[8]),
                name=" ".join(fields[9:]),
            )
        )

    if not images:
        raise ValueError(f"No images found in {images_path}")

    images.sort(key=lambda rec: rec.name.lower())
    return images


def build_thin_prism_fisheye_map_to_pinhole(
    distorted_camera: ColmapCamera,
    undistorted_camera: ColmapCamera,
) -> Tuple[np.ndarray, np.ndarray]:
    """For every pixel of the pinhole camera, its position in the distorted image (cv2.remap maps)."""
    if distorted_camera.model.upper() != "THIN_PRISM_FISHEYE":
        raise ValueError(
            f"Expected distorted camera model THIN_PRISM_FISHEYE, got {distorted_camera.model}"
        )
    dist_params = np.asarray(distorted_camera.params, dtype=np.float64)
    if dist_params.size != 12:
        raise ValueError(
            f"THIN_PRISM_FISHEYE camera {distorted_camera.camera_id} needs 12 params, got {dist_params.size}"
        )
    if undistorted_camera.model.upper() != "PINHOLE":
        raise ValueError(
            f"Expected undistorted camera model PINHOLE, got {undistorted_camera.model}"
        )

    fx_d, fy_d, cx_d, cy_d, k1, k2, p1, p2, k3, k4, sx1, sy1 = dist_params
    fx_u, fy_u, cx_u, cy_u = undistorted_camera.params[:4]

    width_u = int(undistorted_camera.width)
    height_u = int(undistorted_camera.height)

    grid_u, grid_v = np.meshgrid(
        np.arange(width_u, dtype=np.float64),
        np.arange(height_u, dtype=np.float64),
    )

    x = (grid_u - cx_u) / fx_u
    y = (grid_v - cy_u) / fy_u

    r = np.sqrt(x * x + y * y)
    theta = np.arctan(r)
    safe_r = np.where(r > 1e-12, r, 1.0)
    scale = np.where(r > 1e-12, theta / safe_r, 1.0)

    u_d = x * scale
    v_d = y * scale
    theta2 = theta * theta
    theta4 = theta2 * theta2
    theta6 = theta4 * theta2
    theta8 = theta4 * theta4

    t_r = 1.0 + k1 * theta2 + k2 * theta4 + k3 * theta6 + k4 * theta8
    u_n = (
        u_d * t_r
        + 2.0 * p1 * u_d * v_d
        + p2 * (theta2 + 2.0 * u_d * u_d)
        + sx1 * theta2
    )
    v_n = (
        v_d * t_r
        + 2.0 * p2 * u_d * v_d
        + p1 * (theta2 + 2.0 * v_d * v_d)
        + sy1 * theta2
    )

    map_x = (fx_d * u_n + cx_d).astype(np.float32)
    map_y = (fy_d * v_n + cy_d).astype(np.float32)
    return map_x, map_y


def discover_scenes(input_root: Path) -> List[Path]:
    scenes = [
        scene_dir
        for scene_dir in sorted(input_root.iterdir())
        if scene_dir.is_dir() and (scene_dir / "dslr_calibration_jpg" / "images.txt").is_file()
    ]
    if not scenes:
        raise FileNotFoundError(
            f"No ETH3D scenes found under {input_root}. Expected <scene>/dslr_calibration_jpg/images.txt"
        )
    return scenes


def load_depth_map(path: Path, width: int, height: int) -> np.ndarray:
    depth = np.fromfile(path, dtype="<f4")
    expected_size = int(width) * int(height)
    if depth.size != expected_size:
        raise ValueError(
            f"Depth map {path} has {depth.size} values, expected {expected_size} for {width}x{height}"
        )
    return depth.reshape((int(height), int(width)))


def w2c_to_c2w(
    qw: float,
    qx: float,
    qy: float,
    qz: float,
    tx: float,
    ty: float,
    tz: float,
) -> torch.Tensor:
    rotation = quaternion_to_rotation_matrix(
        torch.tensor([[qw, qx, qy, qz]], dtype=torch.float32)
    )[0]
    w2c = torch.eye(4, dtype=torch.float32)
    w2c[:3, :3] = rotation
    w2c[:3, 3] = torch.tensor([tx, ty, tz], dtype=torch.float32)
    return torch.linalg.inv(w2c)


def encode_depth_array(
    path: Path,
    width: int,
    height: int,
    map_x: np.ndarray,
    map_y: np.ndarray,
) -> np.ndarray:
    """Depth map of a distorted image, remapped (nearest neighbour) to the pinhole camera."""
    depth = load_depth_map(path, width=width, height=height)
    undistorted = cv2.remap(
        depth,
        map_x,
        map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=np.inf,
    ).astype(np.float32, copy=False)
    return np.ascontiguousarray(undistorted, dtype=np.float32)


def write_text_matrix(path: Path, matrix: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    np.savetxt(tmp_path, matrix, fmt="%.10f")
    tmp_path.replace(path)


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_bytes(data)
    tmp_path.replace(path)


def write_depth_png(path: Path, depth_array: np.ndarray) -> None:
    """Save a float32 depth array in metres as uint16 PNG in mm (inf / invalid -> 0)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")

    depth_mm = np.where(
        np.isfinite(depth_array),
        np.clip(depth_array * 1000.0, 0, 65535),
        0,
    ).astype(np.uint16)

    depth_img = Image.fromarray(depth_mm, mode="I;16")
    depth_img.save(tmp_path, format="PNG")
    tmp_path.replace(path)


def write_json_atomic(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(json.dumps(obj, indent=2, sort_keys=True))
    tmp_path.replace(path)


def process_scene(scene_dir: Path, ref_scene_dir: Path, scene_output_dir: Path) -> int:
    """Export one scene; returns the number of frames written."""
    cameras = parse_colmap_cameras(scene_dir / "dslr_calibration_jpg" / "cameras.txt")
    images = parse_colmap_images(scene_dir / "dslr_calibration_jpg" / "images.txt")

    ref_calibration_dir = ref_scene_dir / "dslr_calibration_undistorted"
    if not (ref_calibration_dir / "cameras.txt").is_file() or not (ref_calibration_dir / "images.txt").is_file():
        raise FileNotFoundError(f"Could not find the undistorted ETH3D calibration under {ref_calibration_dir}")
    ref_cameras = parse_colmap_cameras(ref_calibration_dir / "cameras.txt")
    ref_images_by_basename = {
        Path(rec.name).name.lower(): rec for rec in parse_colmap_images(ref_calibration_dir / "images.txt")
    }

    # resolve every frame before writing anything
    frames = []
    for record in images:
        basename = Path(record.name).name
        ref_record = ref_images_by_basename.get(basename.lower())
        if ref_record is None:
            raise KeyError(f"Image {record.name!r} is missing from {ref_calibration_dir / 'images.txt'}")
        undistorted_image_path = ref_scene_dir / "images" / ref_record.name
        depth_path = scene_dir / "ground_truth_depth" / "dslr_images" / basename
        for path in (undistorted_image_path, depth_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing file: {path}")
        frames.append((record, cameras[record.camera_id], ref_cameras[ref_record.camera_id],
                       undistorted_image_path, depth_path))

    undistort_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    for frame_idx, (record, camera, ref_camera, undistorted_image_path, depth_path) in enumerate(frames):
        map_key = (camera.camera_id, ref_camera.camera_id)
        if map_key not in undistort_cache:
            undistort_cache[map_key] = build_thin_prism_fisheye_map_to_pinhole(camera, ref_camera)
        map_x, map_y = undistort_cache[map_key]

        depth_array = encode_depth_array(
            depth_path,
            width=camera.width,
            height=camera.height,
            map_x=map_x,
            map_y=map_y,
        )

        c2w = w2c_to_c2w(
            record.qw,
            record.qx,
            record.qy,
            record.qz,
            record.tx,
            record.ty,
            record.tz,
        )
        fx, fy, cx, cy = ref_camera.params[:4]
        intrinsics = np.array(
            [
                [fx, 0.0, cx, 0.0],
                [0.0, fy, cy, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

        frame_name = f"frame_{frame_idx:04d}"
        write_bytes_atomic(scene_output_dir / "color" / f"{frame_name}.jpg", undistorted_image_path.read_bytes())
        write_text_matrix(scene_output_dir / "pose" / f"{frame_name}.txt", c2w.numpy())
        write_text_matrix(scene_output_dir / "intrinsic" / f"intrinsic_color_{frame_name}.txt", intrinsics)
        write_text_matrix(scene_output_dir / "intrinsic" / f"intrinsic_depth_{frame_name}.txt", intrinsics)
        write_depth_png(scene_output_dir / "depth" / f"{frame_name}.png", depth_array)

    # written last: marks the scene as complete for --skip_existing
    metadata = {
        "scene": scene_dir.name,
        "frame_count": len(frames),
        "image_names": [record.name for record, *_ in frames],
    }
    write_json_atomic(scene_output_dir / "metadata.json", metadata)
    return len(frames)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export ETH3D scenes into one folder per scene (undistorted images, depth, poses, intrinsics)"
    )
    parser.add_argument(
        "--input_root",
        required=True,
        help="Root with <scene>/dslr_calibration_jpg and <scene>/ground_truth_depth",
    )
    parser.add_argument(
        "--undistorted_reference_root",
        required=True,
        help="Root with the official undistorted scenes: <scene>/dslr_calibration_undistorted and "
        "<scene>/images/dslr_images_undistorted",
    )
    parser.add_argument(
        "--output_root",
        required=True,
        help="Output root; scenes go to <output_root>/<split>/<scene>/",
    )
    parser.add_argument(
        "--split",
        choices=["train", "test"],
        default="test",
        help="Name of the folder created under output_root",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip scenes that were already exported completely",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_root = Path(args.input_root)
    reference_root = Path(args.undistorted_reference_root)
    output_root = Path(args.output_root)

    for root in (input_root, reference_root):
        if not root.is_dir():
            raise FileNotFoundError(f"Directory not found: {root}")

    output_root.mkdir(parents=True, exist_ok=True)
    log_file = output_root / f"eth3d_export_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
        force=True,
    )
    logger = logging.getLogger(__name__)

    scenes = discover_scenes(input_root)
    logger.info("Found %d ETH3D scenes under %s", len(scenes), input_root)
    logger.info("Writing per-scene folders to %s/%s", output_root, args.split)

    processed = 0
    skipped_existing = 0
    frames_written = 0
    errors = 0

    for scene_dir in scenes:
        scene_output_dir = output_root / args.split / scene_dir.name
        if args.skip_existing and (scene_output_dir / "metadata.json").exists():
            logger.info("- skipped existing %s", scene_dir.name)
            skipped_existing += 1
            continue

        try:
            n_frames = process_scene(scene_dir, reference_root / scene_dir.name, scene_output_dir)
        except Exception:
            errors += 1
            logger.exception("%s failed", scene_dir.name)
            continue
        processed += 1
        frames_written += n_frames
        logger.info("%s | %d frames", scene_dir.name, n_frames)

    logger.info(
        "Done | processed=%d skipped_existing=%d frames_written=%d errors=%d | log=%s",
        processed,
        skipped_existing,
        frames_written,
        errors,
        log_file,
    )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
