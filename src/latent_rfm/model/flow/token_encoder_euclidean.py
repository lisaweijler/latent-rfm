from typing import Optional

import torch
from torch import Tensor

from latent_rfm.model.flow.token_encoder_riemannian import RiemannianFlowModel


class EuclideanFlowModel(RiemannianFlowModel):
    """Euclidean flow-matching ablation (Sec. 4.3): same network, flat geometry.

    The latent is standardised per channel with training-set statistics (buffers saved
    with the checkpoint; the camera-token slot has its own statistics), noise is
    x_0 ~ N(0, I), the interpolant is linear and the velocity unconstrained.
    ``generate()`` integrates in standardised space and returns raw backbone tokens.
    """

    def __init__(self, *args, token_mean: Optional[Tensor] = None, token_std: Optional[Tensor] = None,
                 cam_token_mean: Optional[Tensor] = None, cam_token_std: Optional[Tensor] = None, **kwargs):
        super().__init__(*args, **kwargs)
        D = self.input_dim

        def buf(x, fallback):
            return fallback.clone() if x is None else x.detach().clone().float().view(1, 1, D)

        mean = buf(token_mean, torch.zeros(1, 1, D))
        std = buf(token_std, torch.ones(1, 1, D))
        self.register_buffer("token_mean", mean)
        self.register_buffer("token_std", std)
        self.register_buffer("cam_token_mean", buf(cam_token_mean, mean))
        self.register_buffer("cam_token_std", buf(cam_token_std, std))

    def _slot_stats(self, T: int):
        """(mean, std) for a token axis of length T: [camera, patches] or patches only."""
        if T == self.tokens_per_frame:
            mean = torch.cat([self.cam_token_mean, self.token_mean.expand(1, T - 1, -1)], dim=1)
            std = torch.cat([self.cam_token_std, self.token_std.expand(1, T - 1, -1)], dim=1)
            return mean, std
        if T == self.num_patches:
            return self.token_mean, self.token_std
        raise ValueError(f"cannot standardise a token axis of length {T}")

    def standardise(self, x: Tensor) -> Tensor:
        """raw tokens -> standardised space. x: (..., T, D)."""
        mean, std = self._slot_stats(x.shape[-2])
        return (x - mean) / std

    def destandardise(self, x: Tensor) -> Tensor:
        """standardised space -> raw tokens. x: (..., T, D)."""
        mean, std = self._slot_stats(x.shape[-2])
        return x * std + mean

    @torch.inference_mode()
    def generate(self, x_0, source_tokens, target_pose, K, steps=20, time_shift_s=6.0):
        """Euler integration of dx/dt = v(x, t) in standardised space on the shifted time grid.

        ``x_0`` and ``source_tokens`` are standardised. Returns raw backbone tokens.
        """
        self.eval()
        B = source_tokens.shape[0]
        u = torch.linspace(0, 1, steps + 1, device=source_tokens.device)
        timesteps = u / (u + time_shift_s * (1.0 - u))

        x = x_0
        for i in range(steps):
            t_curr, t_next = float(timesteps[i].item()), float(timesteps[i + 1].item())
            v = self(x_t=x, t=torch.ones(B, device=x.device) * t_curr, source_tokens=source_tokens,
                     target_pose=target_pose, K_intrinsics=K)
            x = x + (t_next - t_curr) * v
        return self.destandardise(x)
