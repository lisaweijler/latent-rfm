import torch


def relative_target_pose(poses_c2w):
    """Camera-to-world of the target (last frame) relative to the first frame of the window.

    poses_c2w: (B, S_total, 4, 4); frame 0 is the reference, frame -1 the target.
    """
    return (torch.linalg.inv(poses_c2w[:, 0]).unsqueeze(1) @ poses_c2w)[:, -1]


def get_rays_batch(poses, K, H, W, P_h, P_w):
    """World-space rays through the patch centres of a batch of cameras.

    Args:
        poses: (B, 4, 4) camera-to-world matrices, or (B, N, 4, 4) for N cameras per sample
        K:     (B, 3, 3) intrinsics, or (B, N, 3, 3)
        H, W:  image height and width (e.g. 294, 518)
        P_h, P_w: number of patches vertically and horizontally (e.g. 21, 37)

    Returns:
        rays: (B, N * P_h * P_w, 6), per ray the origin followed by the unit direction
    """
    if poses.dim() == 3:
        poses = poses.unsqueeze(1)  # (B, 1, 4, 4)
        K = K.unsqueeze(1)  # (B, 1, 3, 3)

    B, N, _, _ = poses.shape
    device = poses.device

    # patch centres in pixel coordinates
    i, j = torch.meshgrid(
        torch.linspace(0.5, H - 0.5, P_h, device=device),
        torch.linspace(0.5, W - 0.5, P_w, device=device),
        indexing="ij",
    )

    i, j = i.flatten(), j.flatten()  # (P_total,)
    P_total = i.shape[0]

    # unproject to camera coordinates at z = 1
    fx = K[..., 0, 0].unsqueeze(-1)  # (B, N, 1)
    fy = K[..., 1, 1].unsqueeze(-1)
    cx = K[..., 0, 2].unsqueeze(-1)
    cy = K[..., 1, 2].unsqueeze(-1)

    dirs_x = (j - cx) / fx
    dirs_y = (i - cy) / fy
    dirs_z = torch.ones_like(dirs_x)
    rays_d_cam = torch.stack([dirs_x, dirs_y, dirs_z], dim=-1)  # (B, N, P, 3)

    # rotate to the world frame and normalise
    R = poses[..., :3, :3]  # (B, N, 3, 3)
    t = poses[..., :3, 3]  # (B, N, 3)

    rays_d = (R.unsqueeze(2) @ rays_d_cam.unsqueeze(-1)).squeeze(-1)
    rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)

    # the ray origin is the camera centre
    rays_o = t.unsqueeze(2).expand(-1, -1, P_total, -1)

    rays = torch.cat([rays_o, rays_d], dim=-1)  # (B, N, P, 6)

    if N == 1:
        return rays.squeeze(1)  # (B, P, 6)
    else:
        return rays.reshape(B, -1, 6)
