"""Training of the MAE-style ViT RGB decoder on frozen VGGT tokens (App. B.1; the design
follows GLD's stage-1 decoder).

Images -> frozen VGGT-1B aggregator -> 8192-d patch tokens -> decoder -> RGB.
Loss = recon_weight * L1 + lpips_weight * LPIPS + disc_weight * adaptive_weight * G loss.
The adversarial term uses a patch discriminator on a frozen DINO backbone, fed with
DiffAug-augmented random crops (hinge loss; VQGAN adaptive weight at the last decoder layer).
The discriminator trains from ``disc_update_start_step`` on the detached, 8-bit quantised
reconstruction of the generator step; the generator sees the adversarial term from
``disc_start_step``. The decoder and VGGT run under autocast, the losses in fp32.

A batch of B sequences with S views is B * S images. The schedule is step-based (``max_steps``).
"""
from __future__ import annotations

import glob
import logging
import math
import os
import time
from dataclasses import asdict
from typing import Dict

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import wandb
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from tqdm import tqdm

from latent_rfm.engine.ema import EMA
from latent_rfm.engine.trainer_base import all_ranks_any
from latent_rfm.model.mae_rgb.disc import LPIPS, DiffAug, DinoDiscriminator, hinge_d_loss, hinge_g_loss
from latent_rfm.utils.token_extraction import TOKEN_LAYERS


def _warmup_cosine_hold(step: int, warmup: int, decay_end: int, final_ratio: float) -> float:
    """lr multiplier: linear warmup -> cosine to final_ratio at decay_end -> constant."""
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    if step >= decay_end:
        return final_ratio
    span = max(decay_end - warmup, 1)
    prog = (step - warmup) / span
    return final_ratio + (1.0 - final_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


class VGGTRGBMAEGANTrainer:
    def __init__(self, model, train_loader, val_loaders: Dict[str, object], backbone, cfg, ddp_sampler):
        self.cfg = cfg
        self.mcfg = cfg.mae_rgb
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.global_rank = int(os.environ.get("RANK", 0))
        self.is_main_process = self.global_rank == 0
        self.device = torch.device(f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16

        self.backbone = backbone.to(self.device).eval()
        self.model = model.to(self.device)  # DDP(VGGTMAERGBHead)
        self.train_loader = train_loader
        self.val_loaders = val_loaders
        self.ddp_sampler = ddp_sampler
        unwrapped = self.model.module if hasattr(self.model, "module") else self.model
        self.head = unwrapped
        self.last_layer = unwrapped.last_layer

        # ---- losses ----
        self.lpips = LPIPS().to(self.device).eval()
        for p in self.lpips.parameters():
            p.requires_grad_(False)
        if not self.mcfg.dino_ckpt_path:
            raise ValueError("the discriminator needs mae_rgb.dino_ckpt_path")
        self.disc_module = DinoDiscriminator(device=self.device, dino_ckpt_path=self.mcfg.dino_ckpt_path,
                                             ks=self.mcfg.disc_ks,
                                             using_spec_norm=self.mcfg.disc_spec_norm).to(self.device)
        self.disc_aug = DiffAug(prob=self.mcfg.diffaug_prob)
        self.disc = self.disc_module
        if dist.is_initialized():
            self.disc = nn.parallel.DistributedDataParallel(
                self.disc_module, device_ids=[self.device.index], broadcast_buffers=False
            )

        # ---- EMA ----
        self.ema = EMA(unwrapped, decay=cfg.train.ema_decay).to(self.device) if cfg.train.use_ema else None

        # ---- optimizers / schedulers ----
        betas = tuple(self.mcfg.betas)
        self.optimizer = torch.optim.AdamW(
            [p for p in unwrapped.parameters() if p.requires_grad],
            lr=cfg.train.init_lr, betas=betas, weight_decay=cfg.train.weight_decay,
        )
        self.disc_optimizer = torch.optim.AdamW(
            [p for p in self.disc_module.parameters() if p.requires_grad],
            lr=self.mcfg.disc_lr, betas=betas, weight_decay=self.mcfg.disc_weight_decay,
        )
        g_final = self.mcfg.final_lr / cfg.train.init_lr
        d_final = self.mcfg.disc_final_lr / self.mcfg.disc_lr
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda s: _warmup_cosine_hold(s, self.mcfg.warmup_steps, self.mcfg.decay_end_step, g_final)
        )
        self.disc_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.disc_optimizer, lambda s: _warmup_cosine_hold(s, self.mcfg.disc_warmup_steps, self.mcfg.disc_decay_end_step, d_final)
        )
        self.clip_grad = cfg.train.max_grad_norm  # 0 disables clipping

        # ---- metrics ----
        self.psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(self.device)
        self.ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)

        self.global_step = 0
        self.run_dir = None
        self._last_saved_step = -1

        if self.is_main_process:
            n_dec = sum(p.numel() for p in unwrapped.parameters() if p.requires_grad)
            n_disc = sum(p.numel() for p in self.disc_module.parameters() if p.requires_grad)
            logging.info(f"MAE decoder trainable params: {n_dec/1e6:.2f}M | disc heads: {n_disc/1e6:.2f}M")
            logging.info(
                f"Loss weights: recon={self.mcfg.recon_weight} lpips={self.mcfg.lpips_weight} "
                f"disc={self.mcfg.disc_weight} (adaptive={self.mcfg.adaptive_weight}); "
                f"D trains from step {self.mcfg.disc_update_start_step}, G adversarial from {self.mcfg.disc_start_step}; "
                f"max_steps={self.mcfg.max_steps}"
            )

    # ------------------------------------------------------------------ tokens
    @torch.no_grad()
    def _get_tokens_from_img(self, images):
        """images (B, S, 3, H, W) in [0, 1] -> patch tokens (B, S, P, 8192)."""
        with torch.autocast(device_type="cuda", dtype=self.dtype, enabled=self.device.type == "cuda"):
            agg, ps_idx = self.backbone.aggregator(images)
            tokens = torch.cat([agg[i][:, :, ps_idx:] for i in TOKEN_LAYERS], dim=-1)
        del agg
        if torch.isnan(tokens).any():
            logging.error(f"[Rank {self.global_rank}] NaNs in VGGT tokens")
        return tokens.float()

    def _unpack_batch(self, batch):
        return batch["processed_images"][0].to(self.device, non_blocking=True)

    def _decode(self, tokens, imgs):
        """-> recon (B*S, 3, H, W) in [0,1] space (unclamped), fp32."""
        with torch.autocast(device_type="cuda", dtype=self.dtype, enabled=self.device.type == "cuda"):
            rgb, _ = self.model(tokens, imgs)
        B, S, H, W, _ = rgb.shape
        return rgb.float().permute(0, 1, 4, 2, 3).reshape(B * S, 3, H, W)

    # ------------------------------------------------------------------ GAN helpers
    def _rand_crop_params(self, x):
        c = self.mcfg.disc_crop
        return T.RandomCrop.get_params(x, output_size=(c, c))

    def _adaptive_weight(self, recon_loss, gan_loss):
        r = torch.autograd.grad(recon_loss, self.last_layer, retain_graph=True)[0]
        g = torch.autograd.grad(gan_loss, self.last_layer, retain_graph=True)[0]
        w = torch.norm(r) / (torch.norm(g) + 1e-6)
        return torch.clamp(w, 0.0, self.mcfg.max_d_weight).detach()

    # ------------------------------------------------------------------ train
    def train_step(self, batch):
        """One generator and (from ``disc_update_start_step``) one discriminator update.
        Returns the logged statistics, or None if the batch was skipped (non-finite loss)."""
        m = self.mcfg
        step = self.global_step
        use_gan = step >= m.disc_start_step and m.disc_weight > 0
        train_disc = step >= m.disc_update_start_step and m.disc_weight > 0
        use_lpips = step >= m.lpips_start_step and m.lpips_weight > 0

        self.model.train()
        imgs = self._unpack_batch(batch)                       # (B,S,3,H,W) in [0,1]
        B, S, _, H, W = imgs.shape
        target = imgs.reshape(B * S, 3, H, W).float()
        target_pm1 = target * 2.0 - 1.0
        tokens = self._get_tokens_from_img(imgs)

        # ---- generator step ----
        self.optimizer.zero_grad(set_to_none=True)
        recon = self._decode(tokens, imgs)
        recon_pm1 = recon * 2.0 - 1.0

        rec_loss = F.l1_loss(recon, target)
        lpips_loss = self.lpips(target_pm1, recon_pm1) if use_lpips else recon.new_zeros(())
        recon_total = m.recon_weight * rec_loss + m.lpips_weight * lpips_loss

        stats = {}
        if use_gan:
            self.disc.eval()   # D in eval mode for the generator's adversarial term
            i, j, h, w = self._rand_crop_params(recon_pm1)
            fake_aug = self.disc_aug.aug(TF.crop(recon_pm1, i, j, h, w))
            # the underlying module, not the DDP wrapper: the discriminator gets no gradient step here
            logits_fake = self.disc_module.classify(fake_aug)
            gan_loss = hinge_g_loss(logits_fake)
            adaptive = self._adaptive_weight(recon_total, gan_loss) if m.adaptive_weight else recon.new_ones(())
            total = recon_total + m.disc_weight * adaptive * gan_loss
            stats["gan/g_loss"] = gan_loss.item()
            stats["gan/adaptive_weight"] = adaptive.item()
        else:
            total = recon_total

        nonfinite = not bool(torch.isfinite(total))
        if nonfinite:
            logging.error(f"[Rank {self.global_rank}] non-finite loss at step {step}; skipping the batch")
            # Backward through a zero loss instead, so that DDP's gradient reduction still
            # runs on this rank.
            total = sum(p.sum() for p in self.head.parameters() if p.requires_grad) * 0.0
        total.backward()
        # Every rank takes the same decision: no generator, EMA or discriminator update.
        if all_ranks_any(nonfinite, self.device):
            self.optimizer.zero_grad(set_to_none=True)
            return None
        if self.clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(self.head.parameters(), self.clip_grad)
        self.optimizer.step()
        self.lr_scheduler.step()
        if self.ema is not None:
            self.ema.update_ema()

        stats.update({
            "loss/total": total.item(), "loss/recon_l1": rec_loss.item(),
            "loss/lpips": float(lpips_loss), "lr/generator": self.optimizer.param_groups[0]["lr"],
        })

        # ---- discriminator step ----
        if train_disc:
            fake = recon_pm1.detach().clamp(-1.0, 1.0)
            if m.disc_quantize_fake:
                fake = torch.round((fake + 1.0) * 127.5) / 127.5 - 1.0
            self.disc.train()
            for _ in range(m.disc_updates):
                self.disc_optimizer.zero_grad(set_to_none=True)
                i, j, h, w = self._rand_crop_params(target_pm1)
                fake_in = self.disc_aug.aug(TF.crop(fake, i, j, h, w))
                real_in = self.disc_aug.aug(TF.crop(target_pm1, i, j, h, w))
                logits_fake_d, logits_real_d = self.disc(fake_in, real_in)
                d_loss = hinge_d_loss(logits_real_d, logits_fake_d)
                d_loss.backward()
                self.disc_optimizer.step()
                self.disc_scheduler.step()
            self.disc.eval()
            stats.update({
                "gan/d_loss": d_loss.item(),
                "gan/logits_real": logits_real_d.mean().item(),
                "gan/logits_fake": logits_fake_d.mean().item(),
                "gan/d_accuracy": (logits_real_d > logits_fake_d).float().mean().item(),
                "lr/discriminator": self.disc_optimizer.param_groups[0]["lr"],
            })
        self._last_train_vis = (recon.detach()[:1].clamp(0, 1), target[:1])
        return stats

    def fit(self, run_dir):
        self.run_dir = run_dir
        m = self.mcfg
        steps_per_epoch = len(self.train_loader)
        epoch = self.global_step // steps_per_epoch
        log_every = self.cfg.train.log_interval_steps
        vis_every = self.cfg.train.log_vis_freq_step
        val_every = self.cfg.train.val_interval_steps
        save_every = self.cfg.train.save_interval_steps
        if self.is_main_process:
            logging.info(f"Training from step {self.global_step} to {m.max_steps} ({steps_per_epoch} steps/epoch, starting epoch {epoch})")

        t_log = time.time()
        skipped_in_a_row = 0
        while self.global_step < m.max_steps:
            self.ddp_sampler.set_epoch(epoch)
            skip = self.global_step - epoch * steps_per_epoch   # resume mid-epoch: skip consumed batches
            pbar = tqdm(self.train_loader, total=steps_per_epoch, disable=not self.is_main_process, dynamic_ncols=True, desc=f"epoch {epoch}")
            for i, batch in enumerate(pbar):
                if i < skip:
                    continue
                if self.global_step >= m.max_steps:
                    break
                stats = self.train_step(batch)
                if stats is None:
                    skipped_in_a_row += 1
                    if skipped_in_a_row >= 5:
                        raise RuntimeError("5 consecutive batches with a non-finite loss; aborting")
                    continue
                skipped_in_a_row = 0
                self.global_step += 1
                if self.is_main_process:
                    pbar.set_postfix({"l1": f"{stats['loss/recon_l1']:.4f}", "lp": f"{stats['loss/lpips']:.3f}"})
                    if self.global_step % log_every == 0:
                        now = time.time()
                        stats["perf/steps_per_s"] = log_every / max(now - t_log, 1e-6)
                        t_log = now
                        stats["perf/images_per_step_rank"] = int(batch["processed_images"][0].shape[0] * batch["processed_images"][0].shape[1])
                        if torch.cuda.is_available():
                            stats["perf/peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
                        logging.info(f"[step {self.global_step}] " + ", ".join(f"{k}: {v:.4g}" for k, v in stats.items()))
                        if wandb.run is not None:
                            wandb.log(stats, step=self.global_step)
                    if self.global_step % vis_every == 0 and wandb.run is not None:
                        rec, tgt = self._last_train_vis
                        wandb.log({"train/recon_vs_gt": wandb.Image(torch.cat([tgt[0], rec[0]], dim=2).cpu())}, step=self.global_step)
                if self.global_step % save_every == 0:
                    self.save_checkpoint(run_dir, f"step_{self.global_step}.pt")
                if self.global_step % val_every == 0:
                    self.evaluate()
            epoch += 1
        if self.global_step != self._last_saved_step:
            self.save_checkpoint(run_dir, f"step_{self.global_step}.pt")
        self.evaluate()

    # ------------------------------------------------------------------ eval
    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        if self.ema is not None:
            self.ema.backup()
            self.ema.copy_to_model()
        results = {}
        for name, loader in self.val_loaders.items():
            sums = torch.zeros(4, device=self.device)
            n = torch.zeros((), device=self.device)
            vis = None
            for bi, batch in enumerate(tqdm(loader, total=min(len(loader), self.mcfg.val_max_batches), disable=not self.is_main_process, desc=f"val/{name}", leave=False)):
                if bi >= self.mcfg.val_max_batches:
                    break
                imgs = self._unpack_batch(batch)
                B, S, _, H, W = imgs.shape
                target = imgs.reshape(B * S, 3, H, W).float()
                tokens = self._get_tokens_from_img(imgs)
                recon = self._decode(tokens, imgs).clamp(0, 1)
                sums[0] += F.l1_loss(recon, target) * (B * S)
                sums[1] += self.psnr_metric(recon, target) * (B * S)
                sums[2] += self.ssim_metric(recon, target) * (B * S)
                sums[3] += self.lpips(target * 2 - 1, recon * 2 - 1) * (B * S)
                n += B * S
                if vis is None:
                    k = min(self.mcfg.num_vis_images, B * S)
                    vis = torch.cat([target[:k], recon[:k]], dim=2)   # stack GT over recon per image
            if dist.is_initialized():
                dist.all_reduce(sums)
                dist.all_reduce(n)
            if n.item() > 0:
                l1, psnr, ssim, lp = (sums / n).tolist()
                results.update({f"val/{name}/l1": l1, f"val/{name}/psnr": psnr, f"val/{name}/ssim": ssim, f"val/{name}/lpips": lp})
                if self.is_main_process and wandb.run is not None and vis is not None:
                    wandb.log({f"val/{name}/images": [wandb.Image(v.cpu()) for v in vis]}, step=self.global_step)
        if self.ema is not None:
            self.ema.restore_to_model()
        self.model.train()
        if self.is_main_process and results:
            logging.info(f"[val @ step {self.global_step}] " + ", ".join(f"{k}: {v:.4f}" for k, v in results.items()))
            if wandb.run is not None:
                wandb.log(results, step=self.global_step)
        return results

    # ------------------------------------------------------------------ ckpt
    def save_checkpoint(self, run_dir, name):
        if dist.is_initialized():
            dist.barrier()
        if self.is_main_process:
            os.makedirs(run_dir, exist_ok=True)
            state = {
                "model_state_dict": self.head.state_dict(),
                "ema_state_dict": self.ema.state_dict() if self.ema is not None else None,
                "ema_model_state_dict": self.ema.get_ema_model_state_dict() if self.ema is not None else None,
                "disc_state_dict": self.disc_module.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "disc_optimizer_state_dict": self.disc_optimizer.state_dict(),
                "scheduler_state_dict": self.lr_scheduler.state_dict(),
                "disc_scheduler_state_dict": self.disc_scheduler.state_dict(),
                "global_step": self.global_step,
                "cfg": asdict(self.cfg),
                "mae_decoder_config": self.head.cfg.to_dict(),
            }
            path = os.path.join(run_dir, name)
            torch.save(state, path + ".tmp")
            os.replace(path + ".tmp", path)
            logging.info(f"saved checkpoint {path} (step {self.global_step})")
            self._prune(run_dir)
        self._last_saved_step = self.global_step
        if dist.is_initialized():
            dist.barrier()

    def _prune(self, run_dir):
        ckpts = sorted(glob.glob(os.path.join(run_dir, "step_*.pt")), key=lambda p: int(os.path.basename(p)[5:-3]))
        for p in ckpts[: -self.mcfg.keep_last_checkpoints]:
            os.remove(p)
            logging.info(f"pruned {p}")

    def load_checkpoint(self, path):
        ck = torch.load(path, map_location=self.device)
        self.head.load_state_dict(ck["model_state_dict"])
        if self.ema is not None and ck.get("ema_state_dict") is not None:
            self.ema.load_state_dict(ck["ema_state_dict"])
        self.disc_module.load_state_dict(ck["disc_state_dict"])
        self.optimizer.load_state_dict(ck["optimizer_state_dict"])
        self.disc_optimizer.load_state_dict(ck["disc_optimizer_state_dict"])
        self.lr_scheduler.load_state_dict(ck["scheduler_state_dict"])
        self.disc_scheduler.load_state_dict(ck["disc_scheduler_state_dict"])
        self.global_step = int(ck["global_step"])
        self._last_saved_step = self.global_step
        if self.is_main_process:
            logging.info(f"resumed from {path} at step {self.global_step}")
