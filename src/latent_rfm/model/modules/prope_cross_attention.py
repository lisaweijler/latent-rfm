import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from latent_rfm.model.modules.layers import QKNorm
from latent_rfm.utils.prope import PropeDotProductAttention


class ProPECrossAttention(nn.Module):
    """Cross-attention from the target tokens to the context tokens with Projective
    Positional Encoding (PRoPE): the target camera is applied to the queries, the context
    cameras to the keys / values, so attention is aware of the relative geometry.

    Per-frame token layout is ``[camera token, patches]``. The camera tokens have no
    patch position and bypass the projective transforms (content-only attention).
    Pre-norm on the query stream, QK-norm, residual connection.
    """

    def __init__(self, model_dim, head_dim, patches_x, patches_y, img_width, img_height):
        super().__init__()
        assert model_dim % head_dim == 0, "model_dim must be divisible by head_dim"
        self.patches_per_frame = int(patches_x) * int(patches_y)
        self.num_heads = model_dim // head_dim
        helper = dict(head_dim=head_dim, patches_x=patches_x, patches_y=patches_y,
                      image_width=img_width, image_height=img_height)
        self.attn_helper_q = PropeDotProductAttention(**helper)
        self.attn_helper_k = PropeDotProductAttention(**helper)
        self.pre_norm = nn.LayerNorm(model_dim, eps=1e-6)
        self.qk_norm = QKNorm(head_dim)
        self.q_proj = nn.Linear(model_dim, model_dim)
        self.k_proj = nn.Linear(model_dim, model_dim)
        self.v_proj = nn.Linear(model_dim, model_dim)
        self.out_proj = nn.Linear(model_dim, model_dim)

    def forward(self, query, key, value, w2c_q, Ks_q, w2c_k, Ks_k):
        """query (B, F*(T+1), D), key/value (B, S*(T+1), D); w2c_q (B, F, 4, 4), w2c_k (B, S, 4, 4)."""
        self.attn_helper_q._precompute_and_cache_apply_fns(viewmats=w2c_q, Ks=Ks_q)
        self.attn_helper_k._precompute_and_cache_apply_fns(viewmats=w2c_k, Ks=Ks_k)

        # Only the query stream is normalised here.
        Q = rearrange(self.q_proj(self.pre_norm(query)), "b p (h d) -> b h p d", h=self.num_heads)
        K = rearrange(self.k_proj(key), "b sp (h d) -> b h sp d", h=self.num_heads)
        V = rearrange(self.v_proj(value), "b sp (h d) -> b h sp d", h=self.num_heads)
        Q, K = self.qk_norm(Q, K, V)  # before PRoPE, like the self-attention blocks

        T = self.patches_per_frame
        B, H, Lq, d = Q.shape
        S, Fq = w2c_k.shape[1], w2c_q.shape[1]
        assert Lq == Fq * (T + 1), f"query length {Lq} != frames*(patches+1) ({Fq}*{T + 1})"
        assert K.shape[2] == S * (T + 1), (K.shape, S, T)

        Q_r = Q.view(B, H, Fq, T + 1, d)
        K_r, V_r = K.view(B, H, S, T + 1, d), V.view(B, H, S, T + 1, d)
        q_cam, q_pat = Q_r[:, :, :, 0], Q_r[:, :, :, 1:].reshape(B, H, Fq * T, d)
        k_cam, k_pat = K_r[:, :, :, 0], K_r[:, :, :, 1:].reshape(B, H, S * T, d)
        v_cam, v_pat = V_r[:, :, :, 0], V_r[:, :, :, 1:].reshape(B, H, S * T, d)

        q_pat = self.attn_helper_q._apply_to_q(q_pat)
        k_pat = self.attn_helper_k._apply_to_kv(k_pat)
        v_pat = self.attn_helper_k._apply_to_kv(v_pat)
        out = F.scaled_dot_product_attention(torch.cat([q_cam, q_pat], dim=2),
                                             torch.cat([k_pat, k_cam], dim=2),
                                             torch.cat([v_pat, v_cam], dim=2))
        # camera-token outputs bypass the output transform, like their queries
        out_cam = out[:, :, :Fq]
        out_pat = self.attn_helper_q._apply_to_o(out[:, :, Fq:])
        out = torch.cat([out_cam.unsqueeze(3), out_pat.view(B, H, Fq, T, d)], dim=3).view(B, H, Lq, d)
        return query + self.out_proj(rearrange(out, "b h p d -> b p (h d)"))
