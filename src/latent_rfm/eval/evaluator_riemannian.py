"""Generation of evaluation predictions (depth, RGB, point maps) from a trained flow model.

For every evaluation window the context views and the target view are encoded with the
frozen backbone, a target token grid is generated from noise conditioned on the context
tokens and the target camera, and the generated tokens are decoded together with the
context tokens. Predictions are written as ``.npy`` files named
``{scene}_src_{context ids}_tgt_{target id(s)}_{kind}.npy``.
"""

import math
import os
from contextlib import nullcontext

import numpy as np
import torch
from tqdm import tqdm

from latent_rfm.model.flow.preprocessing import apply_layerwise_ln
from latent_rfm.utils.geometry import relative_target_pose
from latent_rfm.utils.token_extraction import strip_cam_token


class EvaluatorRiemannian:
    """Riemannian flow model evaluator (single GPU).

    ``encoder`` is the frozen backbone behind the ``LatentEncoder`` interface; tokens per frame
    are [camera token, patches]. ``model`` may be None when only the backbone is needed.
    """

    def __init__(self, model, val_loader, encoder, rgb_head, cfg):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval() if model is not None else None
        self.encoder = encoder
        self.rgb_head = rgb_head.to(self.device).eval() if rgb_head is not None else None
        self.val_loader = val_loader
        self.token_dtype, self.token_amp_enabled = self._resolve_mode_to_dtype_amp(cfg.train.token_precision_mode)

    @staticmethod
    def _resolve_mode_to_dtype_amp(mode: str):
        """'fp32' | 'fp16' | 'bf16' | 'auto' (bf16 on Ampere and newer) -> (dtype, autocast on)."""
        mode = str(mode).lower()
        if mode not in {"fp32", "fp16", "bf16", "auto"}:
            raise ValueError(f"unsupported precision mode {mode!r}; use fp32|fp16|bf16|auto")
        if mode == "fp32" or not torch.cuda.is_available():
            return torch.float32, False
        if mode == "fp16":
            return torch.float16, True
        if mode == "bf16" or torch.cuda.get_device_capability()[0] >= 8:
            return torch.bfloat16, True
        return torch.float16, True

    def autocast(self):
        """Autocast context of the backbone passes."""
        return torch.cuda.amp.autocast(dtype=self.token_dtype) if self.token_amp_enabled else nullcontext()

    # ------------------------------------------------------------------ sampling
    def to_latent(self, tokens):
        """Map backbone tokens, or Gaussian noise, onto the product of unit spheres: LayerNorm
        each of the four blocks of a token, then scale it to unit norm."""
        return apply_layerwise_ln(tokens, project_to_unitsphere=True)

    def _token_scale(self):
        """Generated tokens live on the unit spheres; the decoders take radius sqrt(D / blocks)."""
        return math.sqrt(self.cfg.model.input_dim // self.cfg.model.num_manifolds)

    def _generate(self, x_0, context_tokens, target_pose, K, steps, time_shift_s):
        """Integrate the flow (in fp32) and return the target token in the decoders' scale."""
        out = self.model.generate(x_0.float(), context_tokens.float(), target_pose, K, steps=steps,
                                  time_shift_s=time_shift_s)
        return out * self._token_scale()

    @staticmethod
    def window_name(batch, b, n_targets=1):
        seq = batch["sequence_idx"][0][b]
        src = "_".join(str(int(x)) for x in seq[:-n_targets])
        tgt = "_".join(str(int(x)) for x in seq[-n_targets:])
        return f"{batch['scene'][b]}_src_{src}_tgt_{tgt}"

    def _report_nan(self, batch, n_targets=1):
        names = [self.window_name(batch, b, n_targets) for b in range(len(batch["scene"]))]
        print(f"[predict] NaN in the backbone tokens; no predictions written for {names}", flush=True)

    @torch.inference_mode()
    def _encode(self, images):
        """Backbone tokens of a batch of windows (context views followed by the target view):
        ``(context tokens, target token, token of the first context frame used for the
        depth-alignment anchor)``."""
        with self.autocast():
            enc = self.encoder.encode(images)
            token_target = enc.tokens(-1, include_cam_token=True)
            token_anchor = enc.tokens(0, include_cam_token=True)
            del enc
            enc = self.encoder.encode(images[:, :-1])
            token_context = enc.tokens(slice(None), include_cam_token=True)
            del enc
        return token_context, token_target, token_anchor

    def _generate_batch_targets(self, batch, generation_steps, timeshift):
        """Encode one batch and generate its target tokens.

        Returns ``(context tokens, target token, anchor token, generated target token)``, the
        first two in the latent space of the flow (fp32; the noise inherits their dtype), or
        None if the backbone produced NaN tokens."""
        images = batch["processed_images"][0].to(self.device)
        target_pose = relative_target_pose(batch["poses_c2w"][0].to(self.device).float())
        token_context, token_target, token_anchor = self._encode(images)
        token_context = self.to_latent(token_context.float())
        token_target = self.to_latent(token_target.float())
        if torch.isnan(token_context).any() or torch.isnan(token_target).any():
            self._report_nan(batch)
            return None
        noise = self.to_latent(torch.randn_like(token_target))
        generated = self._generate(noise, token_context, target_pose, batch["K"][0].to(self.device),
                                   steps=generation_steps, time_shift_s=timeshift)
        return token_context, token_target, token_anchor, generated

    # ------------------------------------------------------------------ outputs
    @torch.inference_mode()
    def save_all_depth_maps(self, save_dir: str, generation_steps: int = 20, timeshift: float = 6.0,
                            save_reference: bool = False):
        """Per window: ``_pred_depth.npy``, the depth ``(H, W)`` of the generated target view,
        and ``_anchor_depth.npy``, the depth of the first context frame, on which the metric
        fits scale and shift. With ``save_reference`` also ``_ref_depth.npy``: the backbone's
        own depth of the real target view, the pseudo ground truth for datasets without
        ground-truth depth (App. C.3)."""
        os.makedirs(save_dir, exist_ok=True)
        for batch in tqdm(self.val_loader, desc="Saving depth", dynamic_ncols=True):
            images = batch["processed_images"][0].to(self.device)
            out = self._generate_batch_targets(batch, generation_steps, timeshift)
            if out is None:
                continue
            token_context, token_target, token_anchor, generated = out

            depth = self.decode_depth(torch.cat([token_context, generated.unsqueeze(1)], dim=1), images)
            anchor_depth = self.decode_depth(self.to_latent(token_anchor.float()), images[:, :1])
            if save_reference:
                ref_depth = self.decode_depth(token_target * self._token_scale(), images[:, -1:])

            for b in range(depth.shape[0]):
                base = os.path.join(save_dir, self.window_name(batch, b))
                np.save(f"{base}_pred_depth.npy", depth[b, -1, ..., 0].cpu().numpy())
                np.save(f"{base}_anchor_depth.npy", anchor_depth[b].squeeze().cpu().numpy())
                if save_reference:
                    np.save(f"{base}_ref_depth.npy", ref_depth[b].squeeze().cpu().numpy())

    @torch.inference_mode()
    def save_all_rgb_maps(self, save_dir: str, generation_steps: int = 20, timeshift: float = 6.0):
        """Per window: ``_pred_rgb.npy``, the generated target view ``(H, W, 3)`` decoded by the
        RGB head."""
        if self.rgb_head is None:
            raise ValueError("RGB predictions need an RGB head")
        os.makedirs(save_dir, exist_ok=True)
        for batch in tqdm(self.val_loader, desc="Saving RGB", dynamic_ncols=True):
            images = batch["processed_images"][0].to(self.device)
            out = self._generate_batch_targets(batch, generation_steps, timeshift)
            if out is None:
                continue
            token_context, _, _, generated = out
            rgb = self.decode_rgb(torch.cat([token_context, generated.unsqueeze(1)], dim=1), images)
            for b in range(rgb.shape[0]):
                base = os.path.join(save_dir, self.window_name(batch, b))
                np.save(f"{base}_pred_rgb.npy", rgb[b, -1].cpu().numpy())

    @torch.inference_mode()
    def save_all_pointmaps(self, save_dir: str, generation_steps: int = 20, timeshift: float = 6.0):
        """Per window (S context views + 2 targets): ``_pred_3d.npy`` with the point maps
        ``(2, H, W, 3)`` of the two generated target views. Each target is generated in its
        own pass from the context tokens; then all S+2 tokens are decoded by the point head
        together."""
        os.makedirs(save_dir, exist_ok=True)
        for batch in tqdm(self.val_loader, desc="Saving point maps", dynamic_ncols=True):
            images = batch["processed_images"][0].to(self.device)  # (B, S+2, C, H, W)
            poses_c2w = batch["poses_c2w"][0].to(self.device)
            K = batch["K"][0].to(self.device)
            B, S = images.shape[0], images.shape[1] - 2

            with self.autocast():
                enc = self.encoder.encode(images[:, :S])
                token_context = enc.tokens(slice(None), include_cam_token=True)
                del enc
            if torch.isnan(token_context).any():
                self._report_nan(batch, n_targets=2)
                continue
            token_context = self.to_latent(token_context)

            ref_inv = torch.linalg.inv(poses_c2w[:, 0])
            P, D = token_context.shape[2], token_context.shape[3]
            generated = []
            for target_pose in (ref_inv @ poses_c2w[:, -2], ref_inv @ poses_c2w[:, -1]):
                noise = torch.randn(B, P, D, device=self.device, dtype=token_context.dtype)
                noise = self.to_latent(noise)
                generated.append(self._generate(noise, token_context, target_pose, K, steps=generation_steps,
                                                time_shift_s=timeshift))

            tokens = torch.cat([token_context, generated[0].unsqueeze(1), generated[1].unsqueeze(1)], dim=1)
            points = self.decode_pointmap(tokens, images)
            for b in range(B):
                base = os.path.join(save_dir, self.window_name(batch, b, n_targets=2))
                np.save(f"{base}_pred_3d.npy", points[b, -2:].cpu().numpy())

    # ------------------------------------------------------------------ decoding
    # ``tokens``: (B, S, 1 + P, D), or (B, 1 + P, D) for a single frame; ``images`` gives the
    # output resolution. The maps come back as (B, S, H, W, C).
    @torch.inference_mode()
    def decode_pointmap(self, tokens, images):
        if not self.encoder.has_point_head:
            raise NotImplementedError(f"{self.encoder.name} has no point-map head")
        tokens = strip_cam_token(tokens if tokens.dim() == 4 else tokens.unsqueeze(1), True)
        return self.encoder.decode_pointmap(tokens, images.shape[-2], images.shape[-1])[0]

    @torch.inference_mode()
    def decode_depth(self, tokens, images):
        tokens = strip_cam_token(tokens if tokens.dim() == 4 else tokens.unsqueeze(1), True)
        return self.encoder.decode_depth(tokens, images.shape[-2], images.shape[-1])[0]

    @torch.inference_mode()
    def decode_rgb(self, tokens, images):
        tokens = strip_cam_token(tokens if tokens.dim() == 4 else tokens.unsqueeze(1), True)
        return self.rgb_head(tokens, images, self.encoder.patch_start_idx)[0]
