"""Machinery shared by the flow trainers: tokens of the frozen backbone, optimizer and
schedule, EMA, the validation / checkpoint cadence, visual logging and checkpoints."""

import logging
import os
import random
from contextlib import contextmanager, nullcontext
from dataclasses import asdict

import lpips
import numpy as np
import torch
import torch.nn.functional as F
import wandb
from einops import rearrange
from matplotlib import pyplot as plt
from skimage.metrics import structural_similarity
from tqdm import tqdm

from latent_rfm.model.encoders import build_encoder
from latent_rfm.utils.geometry import relative_target_pose
from latent_rfm.utils.token_extraction import strip_cam_token

from .ema import EMA


class TqdmLoggingHandler(logging.Handler):
    """Routes log records through ``tqdm.write`` so they do not break the progress bars."""

    def emit(self, record):
        try:
            tqdm.write(self.format(record))
            self.flush()
        except Exception:
            self.handleError(record)


@contextmanager
def fixed_global_rng(seed: int):
    """Run a block under a fixed global RNG state, then restore the previous state.

    Used to draw the visualisation batches, so that they are the same in every run
    without affecting the training randomness.
    """
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    )
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def all_ranks_any(flag: bool, device) -> bool:
    """True if ``flag`` holds on any rank (a collective: every rank must call it)."""
    t = torch.tensor(1 if flag else 0, device=device)
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
    return t.item() > 0


def resolve_precision_mode(mode: str):
    """'fp32' | 'fp16' | 'bf16' | 'auto' (bf16 on Ampere and newer, else fp16)
    -> (autocast dtype, autocast enabled)."""
    mode = str(mode).lower()
    if mode not in {"fp32", "fp16", "bf16", "auto"}:
        raise ValueError(f"Unsupported train.token_precision_mode='{mode}'. Use fp32|fp16|bf16|auto.")
    if mode == "fp32" or not torch.cuda.is_available():
        return torch.float32, False
    if mode == "fp16":
        return torch.float16, True
    if mode == "bf16" or torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16, True
    return torch.float16, True


class TrainerBase:
    def __init__(self, model, train_loader, val_loader, val_loader_re10k, backbone, cfg, ddp_sampler,
                 rgb_head=None):
        """``model``: the DDP-wrapped flow model; ``backbone``: the frozen VGGT / DA3 network;
        ``rgb_head``: optional RGB decoder, used for logged images only."""
        self.cfg = cfg

        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.global_rank = int(os.environ.get("RANK", 0))
        self.is_main_process = self.global_rank == 0

        if self.is_main_process:
            # Replace the console handler by one that writes through tqdm.
            root_logger = logging.getLogger()
            for h in root_logger.handlers[:]:
                if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
                    root_logger.removeHandler(h)
            tqdm_handler = TqdmLoggingHandler()
            tqdm_handler.setFormatter(
                logging.Formatter("%(asctime)s [%(levelname)s] [Rank 0] %(message)s", "%Y-%m-%d %H:%M:%S"))
            root_logger.addHandler(tqdm_handler)

        self.device = torch.device(
            f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu"
        )

        self.backbone = backbone.to(self.device)
        self.encoder = build_encoder(self.cfg.model.latent_backbone, self.backbone)
        self.rgb_head = rgb_head.to(self.device) if rgb_head is not None else None
        self.ddp_sampler = ddp_sampler
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.val_loader_re10k = val_loader_re10k

        self.ema = None
        if self.cfg.train.use_ema:
            self.ema = EMA(self._unwrapped_model(), decay=self.cfg.train.ema_decay)

        self.optimizer = self._configure_optimizer()
        self.token_dtype, self.token_amp_enabled = resolve_precision_mode(self.cfg.train.token_precision_mode)
        self.lr_scheduler = self._get_scheduler()

        # Fixed batches for the logged visualisations, the same in every run.
        with fixed_global_rng(self.cfg.train.vis_batch_seed):
            self.vis_batch_eval = next(iter(self.val_loader))
            self.vis_batch_train = next(iter(self.train_loader))
            self.vis_batch_eval_re10k = next(iter(self.val_loader_re10k))

        self.global_step = 0
        self.run_dir = None
        self._last_saved_checkpoint_step = -1
        self._last_validated_step = -1
        self._lpips_model = None

        if self.is_main_process and wandb.run is not None:
            wandb.watch(self.model, log="all", log_freq=500)

        if self.is_main_process:
            logging.info("Trainer on %s | latent backbone %s | backbone autocast %s | EMA %s",
                         self.device, self.cfg.model.latent_backbone,
                         str(self.token_dtype).replace("torch.", "") if self.token_amp_enabled else "off",
                         f"decay {self.cfg.train.ema_decay}" if self.ema is not None else "off")

    def _unwrapped_model(self):
        return self.model.module if hasattr(self.model, "module") else self.model

    @staticmethod
    def _barrier():
        if torch.distributed.is_initialized():
            torch.distributed.barrier()

    def _configure_optimizer(self):
        decay = set()
        no_decay = set()

        whitelist_weight_modules = (torch.nn.Linear, torch.nn.Conv2d)
        blacklist_module_names = {"LayerNorm", "RMSNorm", "GroupNorm", "Embedding"}
        special_no_decay_names = {"log_s", "logs", "log_gamma", "alpha", "scale", "g"}

        for mn, m in self.model.named_modules():
            for pn, p in m.named_parameters():
                fpn = f"{mn}.{pn}" if mn else pn
                m_type = m.__class__.__name__

                if pn.endswith("bias"):
                    no_decay.add(fpn)
                    continue
                if pn.endswith("weight") and isinstance(m, whitelist_weight_modules):
                    decay.add(fpn)
                    continue
                if m_type in blacklist_module_names:
                    no_decay.add(fpn)
                    continue
                if pn.split(".")[-1] in special_no_decay_names:
                    no_decay.add(fpn)
                    continue

        param_dict = {pn: p for pn, p in self.model.named_parameters()}
        all_accounted_for = decay | no_decay
        missing = param_dict.keys() - all_accounted_for

        if missing:
            for p_name in missing:
                if "weight" in p_name:
                    decay.add(p_name)
                else:
                    no_decay.add(p_name)

        optim_groups = [
            {
                "params": [param_dict[pn] for pn in sorted(list(decay))],
                "weight_decay": self.cfg.train.weight_decay,
            },
            {
                "params": [param_dict[pn] for pn in sorted(list(no_decay))],
                "weight_decay": 0.0,
            },
        ]

        optimizer = torch.optim.AdamW(optim_groups, lr=self.cfg.train.init_lr)

        if self.is_main_process:
            logging.info(
                f"Optimizer: {len(decay)} weights decaying, {len(no_decay)} parameters non-decaying."
            )
        return optimizer

    def _get_scheduler(self):
        warmup_steps = self.cfg.train.warmup_steps
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=1e-3,
            end_factor=1.0,
            total_iters=warmup_steps,
        )

        post_warmup_steps = self.cfg.train.epochs * len(self.train_loader) - warmup_steps
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=post_warmup_steps, eta_min=1e-6
        )
        return torch.optim.lr_scheduler.SequentialLR(
            self.optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_steps]
        )

    def _log(self, metrics, step):
        if self.is_main_process and wandb.run is not None:
            wandb.log(metrics, step=step)

    def _enter_eval(self) -> bool:
        """Switch to evaluation with the EMA weights (if enabled). Returns whether EMA is used."""
        if self.ema is not None:
            self.ema.train(False)
            return True
        self.model.eval()
        return False

    def _exit_eval(self):
        """Back to the training weights and training mode."""
        if self.ema is not None:
            self.ema.train(True)
        else:
            self.model.train()

    # ------------------------------------------------------------------ tokens
    @torch.inference_mode()
    def _get_tokens_from_img(self, images):
        """images (B, S, 3, H, W), the target view last. Returns the context tokens
        (B, S - 1, T, D) and the target tokens (B, T, D), camera token included."""
        amp_ctx = torch.autocast("cuda", dtype=self.token_dtype) if self.token_amp_enabled else nullcontext()
        with amp_ctx:
            token_tgt = self.encoder.encode(images).tokens(-1, include_cam_token=True)
            # Second pass: both backbones attend across frames, so the context views are
            # encoded without the target present.
            token_src = self.encoder.encode(images[:, :-1, ...]).tokens(slice(None), include_cam_token=True)
        return token_src, token_tgt

    def encode_batch(self, batch):
        """Encode a batch of image windows with the frozen backbone.

        Returns the context tokens (B, S, T, D), the target tokens (B, T, D), the target pose
        relative to the first context view (B, 4, 4) and the intrinsics (B, 3, 3)."""
        imgs = batch["processed_images"][0].to(self.device)
        poses_c2w = batch["poses_c2w"][0].to(self.device)
        rel_pose_target = relative_target_pose(poses_c2w.float())
        token_source, token_target = self._get_tokens_from_img(imgs)
        return token_source, token_target, rel_pose_target, batch["K"][0].to(self.device)

    # ------------------------------------------------------------------ decoding (logging only)
    @torch.inference_mode()
    def decode_pointmap(self, tokens, img_h, img_w):
        point_maps, _ = self.encoder.decode_pointmap(strip_cam_token(tokens, True), img_h=img_h, img_w=img_w)
        return rearrange(point_maps, "b s h w c -> (b s) h w c")

    @torch.inference_mode()
    def decode_depth(self, tokens, img_h, img_w):
        depth_maps, _ = self.encoder.decode_depth(strip_cam_token(tokens, True), img_h=img_h, img_w=img_w)
        return rearrange(depth_maps, "b s h w c -> (b s) h w c")

    @torch.inference_mode()
    def decode_rgb(self, tokens, imgs):
        """tokens (B, T, D) of the target view; ``imgs`` (B, S, 3, H, W) gives the image size."""
        tokens = strip_cam_token(tokens.unsqueeze(1), True)
        rgb, _ = self.rgb_head(tokens, imgs[:, -1:, ...])
        return rearrange(rgb, "b s h w c -> (b s) h w c")

    def _log_point_map(self, pred_pts, target_pts, mode, num_points: int = 100_000):
        """Overlay of the predicted (red) and target (green) point clouds."""
        if wandb.run is None:
            return
        pred_np = pred_pts.detach().cpu().numpy()[:num_points, :]
        target_np = target_pts.detach().cpu().numpy()[:num_points, :]
        pred_np = np.hstack([pred_np, np.tile([255, 0, 0], (pred_np.shape[0], 1))])
        target_np = np.hstack([target_np, np.tile([0, 255, 0], (target_np.shape[0], 1))])
        self._log({f"{mode}/point_cloud_overlay": wandb.Object3D(np.vstack([target_np, pred_np]))},
                  step=self.global_step)

    def _log_depth_image(self, pred_depth, target_depth, mode):
        if wandb.run is None:
            return
        cmap = plt.get_cmap("inferno")

        def _depth_to_img(depth_hw):
            d = depth_hw.detach().cpu().float().numpy()
            d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
            dmin, dmax = d.min(), d.max()
            if dmax > dmin:
                d = (d - dmin) / (dmax - dmin)
            return (cmap(d)[:, :, :3] * 255).astype(np.uint8)

        self._log({f"{mode}/depth_pred": wandb.Image(_depth_to_img(pred_depth[0, :, :, 0])),
                   f"{mode}/depth_target": wandb.Image(_depth_to_img(target_depth[0, :, :, 0]))},
                  step=self.global_step)

    def _log_rgb_image(self, pred_rgb, target_rgb, mode):
        if wandb.run is None:
            return
        def _to_img(rgb_hwc):
            arr = rgb_hwc.detach().cpu().float().clamp(0, 1).numpy()
            return (arr * 255).astype(np.uint8)

        self._log({f"{mode}/rgb_pred": wandb.Image(_to_img(pred_rgb[0, :, :, :3])),
                   f"{mode}/rgb_target": wandb.Image(_to_img(target_rgb[0, :, :, :3]))},
                  step=self.global_step)

    @torch.inference_mode()
    def _log_decoded(self, token_target, token_pred, img_h, img_w, mode, imgs):
        """Decode generated and target tokens with the frozen heads (and the RGB decoder, if
        given); log the first sample of the batch and the metrics between the two decodings.
        Main process only."""
        metrics = {}

        if self.encoder.has_point_head:
            pred_pts = self.decode_pointmap(token_pred, img_h, img_w)
            target_pts = self.decode_pointmap(token_target, img_h, img_w)
            metrics[f"{mode}/point_map_loss"] = F.mse_loss(pred_pts, target_pts).item()
            self._log_point_map(rearrange(pred_pts[0], "h w c -> (h w) c"),
                                rearrange(target_pts[0], "h w c -> (h w) c"), mode)

        pred_depth = self.decode_depth(token_pred, img_h, img_w)
        target_depth = self.decode_depth(token_target, img_h, img_w)
        self._log_depth_image(pred_depth, target_depth, mode)
        pred_d = pred_depth[..., 0].float()
        tgt_d = target_depth[..., 0].float()
        mask = tgt_d > 0
        if mask.any():
            prd = pred_d[mask].clamp(min=1e-6)
            tgt = tgt_d[mask].clamp(min=1e-6)
            diff = prd - tgt
            metrics[f"{mode}/depth_rmse"] = torch.sqrt((diff**2).mean()).item()
            metrics[f"{mode}/depth_absrel"] = (diff.abs() / tgt).mean().item()
            ratio = torch.maximum(prd / tgt, tgt / prd)
            for k in (1, 2, 3):
                metrics[f"{mode}/depth_delta{k}"] = (ratio < 1.25**k).float().mean().item()

        if self.rgb_head is not None:
            pred_rgb = self.decode_rgb(token_pred, imgs)
            tgt_rgb = self.decode_rgb(token_target, imgs)
            self._log_rgb_image(pred_rgb, tgt_rgb, mode)
            pred_rgb = pred_rgb.clamp(0, 1).float()
            tgt_rgb = tgt_rgb.clamp(0, 1).float()

            mse = ((pred_rgb - tgt_rgb) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-12)
            metrics[f"{mode}/rgb_psnr"] = (10.0 * torch.log10(1.0 / mse)).mean().item()

            ssim_vals = [structural_similarity(t, p, data_range=1.0, channel_axis=2)
                         for p, t in zip(pred_rgb.cpu().numpy(), tgt_rgb.cpu().numpy())]
            metrics[f"{mode}/rgb_ssim"] = float(np.mean(ssim_vals))

            if self._lpips_model is None:
                self._lpips_model = lpips.LPIPS(net="alex").to(self.device).eval()
            p_chw = pred_rgb.permute(0, 3, 1, 2) * 2.0 - 1.0
            t_chw = tgt_rgb.permute(0, 3, 1, 2) * 2.0 - 1.0
            metrics[f"{mode}/rgb_lpips"] = self._lpips_model(p_chw, t_chw).mean().item()

        self._log(metrics, step=self.global_step)

    # ------------------------------------------------------------------ cadence
    def _maybe_save_checkpoint(self):
        if self.global_step % self.cfg.train.save_interval_steps != 0:
            return
        self.save_checkpoint(self.run_dir, f"step_{self.global_step}.pt")
        self._last_saved_checkpoint_step = self.global_step
        self._barrier()

    def _maybe_validate(self, epoch):
        if self.global_step % self.cfg.train.val_interval_steps != 0:
            return
        log_visuals = self.global_step % self.cfg.train.log_vis_eval_step_freq == 0
        val_loss = self.evaluate(epoch, log_visuals=log_visuals)
        if self.is_main_process:
            logging.info(f"Step {self.global_step}: Val {val_loss:.4f}")
        self.model.train()

    def fit(self, run_dir):
        self.run_dir = run_dir
        epochs = self.cfg.train.epochs
        steps_per_epoch = len(self.train_loader)
        start_epoch = self.global_step // steps_per_epoch
        if self.is_main_process:
            logging.info(f"Starting training loop from epoch {start_epoch} (step {self.global_step})")

        for epoch in range(start_epoch, epochs):
            # A resumed run continues its epoch behind the batches it has already trained on.
            skip_batches = self.global_step - epoch * steps_per_epoch if epoch == start_epoch else 0
            train_loss = self.train_epoch(epoch, skip_batches=skip_batches)
            is_final_epoch = epoch == epochs - 1

            if self.is_main_process and is_final_epoch and self.global_step != self._last_saved_checkpoint_step:
                self.save_checkpoint(run_dir, f"final_step_{self.global_step}.pt")
            self._barrier()
            torch.cuda.empty_cache()

            val_loss = None
            if is_final_epoch and self.global_step != self._last_validated_step:
                val_loss = self.evaluate(epoch, log_visuals=True)

            if self.is_main_process:
                if val_loss is not None:
                    logging.info(f"Epoch {epoch}: Train {train_loss:.4f} | Val {val_loss:.4f}")
                else:
                    logging.info(f"Epoch {epoch}: Train {train_loss:.4f}")
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ checkpoints
    def save_checkpoint(self, run_dir, name):
        """Write the resumable checkpoint ``name`` (``*.pt``) and, with EMA, a copy
        ``*_ema.pt`` whose ``model_state_dict`` holds the EMA weights. Main process only."""
        if not self.is_main_process:
            return
        os.makedirs(run_dir, exist_ok=True)
        state = {
            "model_state_dict": self._unwrapped_model().state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.lr_scheduler.state_dict(),
            "global_step": self.global_step,
            "cfg": asdict(self.cfg),
        }
        if self.ema is not None:
            state["ema_state_dict"] = self.ema.state_dict()
        torch.save(state, os.path.join(run_dir, name))
        if self.ema is not None:
            state["model_state_dict"] = self.ema.get_ema_model_state_dict()
            torch.save(state, os.path.join(run_dir, f"{name[:-3]}_ema.pt"))
        logging.info(f"Checkpoint {name} saved at step {self.global_step}")

    def load_checkpoint(self, checkpoint_path):
        """Resume from a checkpoint written by ``save_checkpoint`` (not a ``*_ema.pt`` copy)."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self._unwrapped_model().load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.global_step = checkpoint["global_step"]
        if self.ema is not None:
            self.ema.load_state_dict(checkpoint["ema_state_dict"])
        self.lr_scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        # A changed train.init_lr rescales the restored learning rate, so that the schedule
        # keeps its shape at the new peak.
        config_lr = float(self.cfg.train.init_lr)
        ckpt_init_lr = float(checkpoint["cfg"]["train"]["init_lr"])
        if abs(config_lr - ckpt_init_lr) / max(abs(ckpt_init_lr), 1e-12) > 1e-6:
            scale = config_lr / ckpt_init_lr
            for g in self.optimizer.param_groups:
                g["lr"] = float(g["lr"]) * scale
                g["initial_lr"] = config_lr
            for sched in [self.lr_scheduler] + list(self.lr_scheduler._schedulers):
                sched.base_lrs = [config_lr for _ in sched.base_lrs]
            if self.is_main_process:
                logging.info(f"train.init_lr changed ({ckpt_init_lr:.3e} -> {config_lr:.3e}): learning rate "
                             f"rescaled to {self.optimizer.param_groups[0]['lr']:.3e}")

        if self.is_main_process:
            logging.info(f"Resumed training from step {self.global_step}")
