"""Velocity network and sampler of the Riemannian flow model (Sec. 3.4).

The network maps a point on the product of hyperspheres (the target view's latent token
grid), the flow time, the context tokens and the relative target camera to a vector field.
Layout: input projection, one self-attention block, then ``num_layers`` x
(PRoPE cross-attention to the context, self-attention), and an AdaLN-modulated linear head
per latent block. The caller projects the output to the tangent space.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from latent_rfm.manifolds.geoopt_product_sphere import GeooptProductSphereManifold
from latent_rfm.model.modules.layers import EmbedND, MLPEmbedder, SingleStreamBlock, timestep_embedding
from latent_rfm.model.modules.prope_cross_attention import ProPECrossAttention
from latent_rfm.utils.geometry import get_rays_batch


IMG_WIDTH = 518  # canonical image width; with 14-px patches a row holds 37 tokens
PATCH_SIZE = 14


class InputProjection(nn.Module):
    """Dense projection of the full ``input_dim`` token (all latent blocks) to ``model_dim``."""

    def __init__(self, input_dim, model_dim):
        super().__init__()
        self.dense = nn.Linear(input_dim, model_dim)

    def forward(self, x):
        return self.dense(x)


class LastLayer(nn.Module):
    """AdaLN-modulated output layer with one linear head per latent block, initialised to
    zero (zero velocity). Every head reads the whole hidden state."""

    def __init__(self, hidden_size: int, out_channels: int, num_blocks: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True))
        self.heads = nn.ModuleList([nn.Linear(hidden_size, out_channels // num_blocks, bias=True)
                                    for _ in range(num_blocks)])
        for head in self.heads:
            nn.init.constant_(head.weight, 0)
            nn.init.constant_(head.bias, 0)
        nn.init.constant_(self.adaLN_modulation[1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[1].bias, 0)

    def forward(self, x: Tensor, vec: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(vec).chunk(2, dim=1)
        x = (1 + scale[:, None, :]) * self.norm_final(x) + shift[:, None, :]
        return torch.cat([head(x) for head in self.heads], dim=-1)


class RiemannianFlowModel(nn.Module):
    """Velocity network ``v(x_t, t, context, target camera)``.

    Tokens per frame are ``[camera token, num_patches patch tokens]`` of ``input_dim`` each,
    split into ``num_blocks`` latent blocks along the channel axis.
    """

    def __init__(self, input_dim, num_patches, model_dim, num_heads, num_layers, num_blocks):
        super().__init__()
        self.num_patches = num_patches
        self.model_dim = model_dim
        self.head_dim = model_dim // num_heads
        self.input_dim = input_dim
        self.img_w = IMG_WIDTH
        self.patches_w = IMG_WIDTH // PATCH_SIZE
        self.patches_h = num_patches // self.patches_w
        self.img_h = self.patches_h * PATCH_SIZE
        self.num_blocks = num_blocks
        self.tokens_per_frame = num_patches + 1  # [camera token, patches]

        # Target-camera ray directions per patch, added to the target tokens.
        self.target_ray_in = nn.Sequential(nn.Linear(3, 256), nn.SiLU(), nn.Linear(256, model_dim))

        self.pe_embedder = EmbedND(dim=self.head_dim, theta=10_000, axes_dim=[self.head_dim // 2] * 2)
        self.time_in = MLPEmbedder(in_dim=model_dim, hidden_dim=model_dim)
        self.context_in = InputProjection(input_dim, model_dim)
        self.noised_token_in = InputProjection(input_dim, model_dim)
        self.init_attn_block = SingleStreamBlock(model_dim, num_heads)
        self.self_attn_blocks = nn.ModuleList([SingleStreamBlock(model_dim, num_heads) for _ in range(num_layers)])
        # One cross-attention to the context before every self-attention block.
        self.prope_cross_attns = nn.ModuleList([
            ProPECrossAttention(model_dim=model_dim, head_dim=self.head_dim, patches_x=self.patches_w,
                                patches_y=self.patches_h, img_width=self.img_w, img_height=self.img_h)
            for _ in range(num_layers)])
        self.final_layer = LastLayer(model_dim, input_dim, num_blocks)

    @torch.inference_mode()
    def generate(self, x_0, source_tokens, target_pose, K, steps=20, time_shift_s=6.0):
        """Integrate the flow from noise ``x_0`` (on the product manifold) to a target token grid.

        Riemannian Euler on a shifted time grid t_k = u_k / (u_k + s (1 - u_k)), u uniform.
        Returns unit-sphere coordinates (scale by sqrt(D / num_blocks) to decode).
        """
        self.eval()
        B = source_tokens.shape[0]
        manifold = GeooptProductSphereManifold(num_blocks=self.num_blocks, total_dim=x_0.shape[-1])
        x0 = manifold.projx(x_0)
        u = torch.linspace(0, 1.0, steps + 1, device=source_tokens.device)
        timesteps = u / (u + time_shift_s * (1.0 - u))

        def odefunc(t_scalar, x_state):
            t = torch.ones(B, device=x_state.device) * float(t_scalar)
            return self(x_t=x_state, t=t, source_tokens=source_tokens, target_pose=target_pose, K_intrinsics=K)

        return manifold.solve_path(odefunc, x0, timesteps)

    def get_token_ids(self, b, device):
        """RoPE ids of one frame: the camera token at (0, 0), patch (r, c) at (r + 1, c + 1)."""
        h, w = torch.meshgrid(torch.arange(self.patches_h, device=device),
                              torch.arange(self.patches_w, device=device), indexing="ij")
        ids = torch.zeros((self.patches_h, self.patches_w, 2), device=device)
        ids[..., 0], ids[..., 1] = h, w
        ids = ids.view(-1, 2).unsqueeze(0).repeat(b, 1, 1) + 1
        return torch.cat([torch.zeros(b, 1, 2, device=device, dtype=ids.dtype), ids], dim=1)

    def forward(self, x_t, t, source_tokens, target_pose, K_intrinsics):
        """
        x_t:           (B, T, D) target tokens at time t (T = tokens_per_frame)
        t:             (B,) flow time, 0 = noise, 1 = data
        source_tokens: (B, S, T, D) context tokens
        target_pose:   (B, 4, 4) target camera-to-world, relative to the first context view
        K_intrinsics:  (B, 3, 3)
        """
        B, S, P, _ = source_tokens.shape
        if P != self.tokens_per_frame:
            raise ValueError(f"expected {self.tokens_per_frame} tokens per frame, got {P}")
        target_pose = target_pose.float()
        K_intrinsics = K_intrinsics.float()

        time_embed = self.time_in(timestep_embedding(t, self.model_dim))
        patch_enc = self.pe_embedder(self.get_token_ids(B, x_t.device))

        source_tokens = self.context_in(rearrange(source_tokens, "b s p d -> b (s p) d"))
        x_t = self.noised_token_in(x_t)
        rays = get_rays_batch(poses=target_pose, K=K_intrinsics, H=self.img_h, W=self.img_w,
                              P_h=self.patches_h, P_w=self.patches_w)  # (B, num_patches, 6), frame-1 coords
        ray_emb = self.target_ray_in(F.normalize(rays[..., 3:], dim=-1).to(x_t.dtype))
        x_t = x_t + torch.cat([ray_emb.new_zeros(B, 1, ray_emb.shape[-1]), ray_emb], dim=1)  # no ray on the camera token

        # PRoPE: queries carry the target camera; the context keys use identity cameras (the
        # context tokens are already in the first view's frame).
        w2c_q = torch.linalg.inv(target_pose.unsqueeze(1))
        K_q = K_intrinsics.unsqueeze(1)
        w2c_k = torch.eye(4, device=source_tokens.device).view(1, 1, 4, 4).expand(B, S, -1, -1)
        K_k = K_intrinsics.unsqueeze(1).expand(B, S, -1, -1)

        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            x_t = self.init_attn_block(x=x_t, vec=time_embed, pe=patch_enc)
            for cross_attn, block in zip(self.prope_cross_attns, self.self_attn_blocks):
                x_t = cross_attn(query=x_t, key=source_tokens, value=source_tokens,
                                 w2c_q=w2c_q, Ks_q=K_q, w2c_k=w2c_k, Ks_k=K_k)
                x_t = block(x=x_t, vec=time_embed, pe=patch_enc)
        return self.final_layer(x_t, vec=time_embed)
