"""Flow-matching trainers: one training / validation loop, two geometries.

``FlowTrainer`` holds everything the two models share (epoch loop, loss bookkeeping,
validation, visual logging, the non-finite guards). A geometry supplies five hooks:

  prepare_tokens(x)            backbone tokens -> the space the flow runs in
  sample_x0(x_1)               the noise sample
  interpolate(x_0, x_1, t)     the point x_t and the target velocity u_t
  project_velocity(x_t, v)     constrain the predicted velocity
  to_decoder_space(tokens)     generated tokens -> the space the frozen heads read

``RiemannianFlowTrainer``: product of unit spheres (Sec. 3). ``EuclideanFlowTrainer``:
the flat ablation with per-channel standardisation (Sec. 4.3).
"""

import logging
import math

import torch
import torch.nn.functional as F
from tqdm import tqdm

from latent_rfm.manifolds.geoopt_product_sphere import GeooptProductSphereManifold
from latent_rfm.model.flow.preprocessing import apply_layerwise_ln

from .trainer_base import TrainerBase, all_ranks_any


class FlowTrainer(TrainerBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_blocks = self.cfg.model.num_manifolds
        self._nonfinite_streak = 0
        self._last_grad_norm = float("nan")

    # ------------------------------------------------------------------ geometry hooks
    def prepare_tokens(self, x):
        raise NotImplementedError

    def sample_x0(self, x_1):
        raise NotImplementedError

    def interpolate(self, x_0, x_1, t):
        raise NotImplementedError

    def project_velocity(self, x_t, v):
        raise NotImplementedError

    def to_decoder_space(self, tokens):
        raise NotImplementedError

    def target_in_decoder_space(self, token_target):
        """The raw target token in the space ``to_decoder_space`` returns generated tokens in."""
        raise NotImplementedError

    # ------------------------------------------------------------------ loss
    def compute_flow_loss(self, v_pred, u_target):
        """Squared velocity error summed over each block's coordinates, averaged over
        tokens and then over the blocks. Returns (loss, per-block losses)."""
        per_block = [((v - u) ** 2).sum(dim=-1).mean()
                     for v, u in zip(torch.chunk(v_pred, self.num_blocks, dim=-1),
                                     torch.chunk(u_target, self.num_blocks, dim=-1))]
        return sum(per_block) / self.num_blocks, per_block

    def criterion(self, pred, target):
        """The flow loss, plus the cosine distance between predicted and target velocity and
        the per-block losses for logging."""
        loss, per_block = self.compute_flow_loss(pred, target)
        cosine = 1.0 - F.cosine_similarity(pred, target, dim=-1).mean()
        return {"loss": loss, "cosine_loss": cosine.item(), "per_block_loss": [x.item() for x in per_block]}

    def generated_tokens_loss_fn(self, pred, target):
        """Cosine + 0.1 * MSE between generated and target tokens (logging only)."""
        cos_loss = 1.0 - F.cosine_similarity(pred, target, dim=-1).mean()
        return cos_loss + 0.1 * F.mse_loss(pred, target)

    def sample_time(self, batch_size, device):
        """Shifted uniform time sampler (t = 0 noise, t = 1 data):

            u ~ U(eps, 1),   t = u / (u + s (1 - u)),   s = train.time_shift

        s > 1 biases the samples toward noise.
        """
        eps = 1e-5
        u = torch.rand(batch_size, device=device) * (1.0 - eps) + eps
        return u / (u + self.cfg.train.time_shift * (1.0 - u))

    # ------------------------------------------------------------------ training
    def train_step(self, batch):
        self.model.train()
        token_source, x_1, rel_pose_target, K_intrinsics = self.encode_batch(batch)

        # A batch with non-finite backbone tokens is skipped on every rank together.
        if all_ranks_any(bool(torch.isnan(x_1).any() or torch.isnan(token_source).any()), self.device):
            logging.warning(f"[Rank {self.global_rank}] Skipping batch at step "
                            f"{self.global_step}: NaNs in extracted tokens.")
            return None

        B = x_1.shape[0]
        token_source = self.prepare_tokens(token_source)
        x_1 = self.prepare_tokens(x_1)
        x_0 = self.sample_x0(x_1)
        t = self.sample_time(B, x_1.device)
        x_t, u_t = self.interpolate(x_0, x_1, t)

        self.optimizer.zero_grad()
        raw_pred = self.model(x_t=x_t, t=t, source_tokens=token_source.clone(),
                              target_pose=rel_pose_target, K_intrinsics=K_intrinsics)
        v_pred = self.project_velocity(x_t, raw_pred)

        # A non-finite output or loss still goes through backward: it reaches the all-reduced
        # gradients, every rank sees a non-finite gradient norm and train_epoch skips the
        # optimizer step on all ranks together.
        if all_ranks_any(not bool(torch.isfinite(v_pred).all()), self.device):
            logging.warning(f"[Rank {self.global_rank}] Non-finite model output at step "
                            f"{self.global_step} -- batch will be dropped by the grad-norm guard.")
        loss_dict = self.criterion(v_pred, u_t)
        if all_ranks_any(not bool(torch.isfinite(loss_dict["loss"]).all()), self.device):
            logging.warning(f"[Rank {self.global_rank}] Non-finite loss at step "
                            f"{self.global_step} -- batch will be dropped by the grad-norm guard.")
        return loss_dict

    def train_epoch(self, epoch, skip_batches=0):
        """One pass over the training loader; the first ``skip_batches`` batches are not
        trained on (resume within an epoch). Returns the mean loss of the optimizer steps."""
        self.ddp_sampler.set_epoch(epoch)
        self.model.train()
        total_loss = total_cosine = 0.0
        total_per_block = [0.0] * self.num_blocks
        num_steps = 0

        pbar = tqdm(enumerate(self.train_loader), total=len(self.train_loader),
                    disable=not self.is_main_process, desc=f"Epoch {epoch}")
        for i, batch in pbar:
            if i < skip_batches:
                continue
            self.optimizer.zero_grad()
            loss_dict = self.train_step(batch)
            if loss_dict is None:  # skipped on all ranks inside train_step
                continue

            loss_dict["loss"].backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.train.max_grad_norm)

            # grad_norm is identical on all ranks after DDP's all-reduce, so every rank
            # takes this branch together. The pre-clip norm is logged.
            self._last_grad_norm = float(grad_norm) if torch.isfinite(grad_norm) else float("nan")
            if not torch.isfinite(grad_norm):
                self._nonfinite_streak += 1
                logging.warning(f"[Rank {self.global_rank}] Non-finite grad norm at step "
                                f"{self.global_step} -- skipping optimizer step "
                                f"(streak {self._nonfinite_streak}).")
                if self._nonfinite_streak >= 5:
                    raise ValueError("5 consecutive non-finite gradient norms; aborting")
                self.optimizer.zero_grad()
                continue

            self.optimizer.step()
            if self.ema is not None:
                self.ema.update_ema()
            self.lr_scheduler.step()
            self._nonfinite_streak = 0

            total_loss += loss_dict["loss"].item()
            total_cosine += loss_dict["cosine_loss"]
            for k, v in enumerate(loss_dict["per_block_loss"]):
                total_per_block[k] += v
            num_steps += 1

            self.global_step += 1
            self._maybe_save_checkpoint()
            self._maybe_validate(epoch)
            if self.is_main_process:
                pbar.set_postfix({"loss": f"{loss_dict['loss'].item():.4f}"})
            self._log_progress_train(epoch, num_steps, total_loss, total_cosine, total_per_block)

        return total_loss / max(num_steps, 1)

    # ------------------------------------------------------------------ logging
    @torch.inference_mode()
    def _log_generation(self, vis_batch, mode):
        """Generate the target of ``vis_batch``; log the token loss, the decoded images and
        their metrics under ``mode``. Main process only."""
        token_source, token_target, rel_pose_target, K_intrinsics = self.encode_batch(vis_batch)
        model = self._unwrapped_model()
        token_target = self.target_in_decoder_space(token_target)

        token_source = self.prepare_tokens(token_source)
        x_0 = self.sample_x0(token_target)
        generated = self.to_decoder_space(model.generate(x_0, token_source, rel_pose_target, K_intrinsics,
                                                         steps=self.cfg.train.vis_generation_steps,
                                                         time_shift_s=self.cfg.train.time_shift))
        loss = self.generated_tokens_loss_fn(generated, token_target).item()
        self._log({f"{mode}/loss_generated_token": loss}, step=self.global_step)
        imgs = vis_batch["processed_images"][0].to(self.device)
        self._log_decoded(token_target, generated, img_h=model.img_h, img_w=model.img_w, mode=mode, imgs=imgs)

    def _log_progress_train(self, epoch, num_steps, total_loss, total_cosine, total_per_block):
        """Running means over the ``num_steps`` optimizer steps of this epoch, and the
        visualisation of the fixed training batch."""
        if self.is_main_process:
            if self.global_step % self.cfg.train.log_interval_steps == 0:
                metrics = {"train/train_loss": total_loss / num_steps,
                           "train/train_loss_cosine": total_cosine / num_steps, "train/epoch": epoch + 1,
                           "train/lr": self.optimizer.param_groups[0]["lr"], "train/grad_norm": self._last_grad_norm}
                for i, v in enumerate(total_per_block):
                    metrics[f"train/train_loss_block_{i}"] = v / num_steps
                self._log(metrics, step=self.global_step)

            if self.global_step % self.cfg.train.log_vis_freq_step == 0 or self.global_step == 1:
                self._log_generation(self.vis_batch_train, "train")

        self._barrier()  # all ranks wait for the logging rank

    # ------------------------------------------------------------------ validation
    @torch.inference_mode()
    def _evaluate_loader(self, loader, desc):
        """Mean over ``loader`` and all ranks of (flow loss, cosine loss, per-block losses)."""
        sums = [0.0] * (2 + self.num_blocks)
        for batch in tqdm(loader, total=len(loader), disable=not self.is_main_process, desc=desc):
            if batch is None:  # empty batch of this rank
                continue
            token_source, x_1, rel_pose_target, K_intrinsics = self.encode_batch(batch)

            x_1 = self.prepare_tokens(x_1)
            token_source = self.prepare_tokens(token_source)
            if torch.isnan(x_1).any() or torch.isnan(token_source).any():
                continue

            x_0 = self.sample_x0(x_1)
            t = self.sample_time(x_1.shape[0], self.device)
            x_t, u_t = self.interpolate(x_0, x_1, t)
            raw_pred = self.model(x_t=x_t, t=t, source_tokens=token_source, target_pose=rel_pose_target,
                                  K_intrinsics=K_intrinsics)
            loss_dict = self.criterion(self.project_velocity(x_t, raw_pred), u_t)
            if torch.isnan(loss_dict["loss"]).any():
                continue
            values = [loss_dict["loss"].item(), loss_dict["cosine_loss"], *loss_dict["per_block_loss"]]
            sums = [a + b for a, b in zip(sums, values)]

        val_metrics = torch.tensor(sums, device=self.device)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(val_metrics, op=torch.distributed.ReduceOp.SUM)
        world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        avg = (val_metrics / (len(loader) * world_size)).tolist()
        return avg[0], avg[1], avg[2:]

    def _log_val(self, prefix, epoch, loss, cosine, per_block, extra=None):
        metrics = {f"{prefix}/loss": loss, f"{prefix}/cosine_loss": cosine, "epoch": epoch + 1, **(extra or {})}
        for i, v in enumerate(per_block):
            metrics[f"{prefix}/loss_block_{i}"] = v
        self._log(metrics, step=self.global_step)

    @torch.inference_mode()
    def evaluate(self, epoch, log_visuals):
        """Validation on ScanNet++ and RealEstate10K with the EMA weights (if enabled), on all
        ranks. Returns the mean of the two validation losses."""
        using_ema = self._enter_eval()
        self._log({"val/using_ema": float(using_ema), "epoch": epoch + 1}, step=self.global_step)
        try:
            val = self._evaluate_loader(self.val_loader, f"Val Epoch {epoch}")
            self._log_val("val", epoch, *val)
            val_re10k = self._evaluate_loader(self.val_loader_re10k, f"Val RE10K Epoch {epoch}")
            val_loss = 0.5 * (val[0] + val_re10k[0])
            self._log_val("val_re10k", epoch, *val_re10k, extra={"val/combined_loss": val_loss})

            if self.is_main_process and log_visuals:
                self._log_generation(self.vis_batch_eval, "val")
                self._log_generation(self.vis_batch_eval_re10k, "val_re10k")
        finally:
            self._exit_eval()

        self._last_validated_step = self.global_step
        self._barrier()
        return val_loss


class RiemannianFlowTrainer(FlowTrainer):
    """Product of unit spheres: geodesic interpolant, conditional velocity by parallel
    transport, tangent projection of the predicted velocity."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        input_dim = self.cfg.model.input_dim
        self.manifold = GeooptProductSphereManifold(num_blocks=self.num_blocks, total_dim=input_dim)
        # The frozen heads read layer-normalised blocks: radius sqrt(block dimension).
        self.radius = math.sqrt(input_dim // self.num_blocks)

    def prepare_tokens(self, x):
        """Layer-normalise each block and project it onto its unit sphere."""
        return apply_layerwise_ln(x, num_blocks=self.num_blocks, project_to_unitsphere=True)

    def sample_x0(self, x_1):
        """A standard Gaussian projected onto the product of unit spheres."""
        return apply_layerwise_ln(torch.randn_like(x_1), num_blocks=self.num_blocks, project_to_unitsphere=True)

    def interpolate(self, x_0, x_1, t):
        orig_dtype = x_0.dtype
        x_0, x_1 = self.manifold.projx(x_0.float()), self.manifold.projx(x_1.float())
        x_t, u_t = self.manifold.cond_u(x_0, x_1, t.view(-1, 1, 1).float())
        return x_t.to(orig_dtype), u_t.to(orig_dtype)

    def project_velocity(self, x_t, v):
        return self.manifold.proju(self.manifold.projx(x_t.float()), v.float()).to(v.dtype)

    def to_decoder_space(self, tokens):
        return tokens * self.radius

    def target_in_decoder_space(self, token_target):
        return self.prepare_tokens(token_target) * self.radius


class EuclideanFlowTrainer(FlowTrainer):
    """Flat ablation: per-channel standardisation (statistics are buffers of the model, with
    separate camera-token statistics), x_0 ~ N(0, I), linear interpolant, unconstrained
    velocity. ``model.generate`` returns raw backbone tokens."""

    def prepare_tokens(self, x):
        return self._unwrapped_model().standardise(x)

    def sample_x0(self, x_1):
        return torch.randn_like(x_1)

    def interpolate(self, x_0, x_1, t):
        t = t.view(-1, 1, 1).float()
        orig_dtype = x_0.dtype
        x0_f, x1_f = x_0.float(), x_1.float()
        return ((1.0 - t) * x0_f + t * x1_f).to(orig_dtype), (x1_f - x0_f).to(orig_dtype)

    def project_velocity(self, x_t, v):
        return v

    def to_decoder_space(self, tokens):
        return tokens

    def target_in_decoder_space(self, token_target):
        return token_target
