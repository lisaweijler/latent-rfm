"""Generate and save the predictions of one evaluation run (the pipeline's presave stage).

``main`` loads a flow model (Riemannian or Euclidean, chosen by its config), the frozen
latent backbone (VGGT or Depth Anything 3) and, for RGB, the RGB decoder, then writes one
prediction per evaluation window:

* ``prediction="depth"``: ``*_pred_depth.npy``, the depth of the target view, plus
  ``*_anchor_depth.npy``, the depth of the first context frame, used by the depth alignment;
  on RealEstate10K also the reference depth ``*_ref_depth.npy``;
* ``prediction="rgb"``: ``*_pred_rgb.npy``, the target view;
* ``prediction="3d"``: ``*_pred_3d.npy``, the point maps of the two target views.
"""

import random

import numpy as np
import torch
from dacite import from_dict
from omegaconf import OmegaConf

from latent_rfm.configs.main_config import MainConfig
from latent_rfm.data.collator import SequenceCollator
from latent_rfm.data.eth3d.eth3d_dataset_3d import ETH3DEval3D
from latent_rfm.data.re10k.re10k_dataset_inference import RE10KEvalOneSided, RE10KEvalTwoSided
from latent_rfm.data.scannetpp.scannetpp_dataset_inference import (
    ScanNetppEval3D, ScanNetppEvalOneSided, ScanNetppEvalTwoSided)
from latent_rfm.eval.evaluator_riemannian import EvaluatorRiemannian
from latent_rfm.model.flow.build import build_flow_model, is_euclidean
from vggt.models.vggt import VGGT

torch.set_num_threads(8)


def load_config(yaml_path: str) -> MainConfig:
    return from_dict(data_class=MainConfig, data=OmegaConf.to_container(OmegaConf.load(yaml_path)))


def get_val_loader(cfg, n_context_views, val_protocol="v1", dataset_name="scannetpp", eval_json_path=None,
                   use_3d_dataset=False):
    """Evaluation loader. ``use_3d_dataset`` selects the two-target windows of the 3D task."""
    common = dict(mode=cfg.dataset.mode, n_context_frames=n_context_views)
    if use_3d_dataset and val_protocol != "v2":
        raise ValueError("the 3D task uses the two-sided protocol (v2)")

    if dataset_name == "scannetpp":
        if use_3d_dataset:
            ds = ScanNetppEval3D(cfg.train.data_dpath, eval_json_path=eval_json_path, **common)
        else:
            cls = ScanNetppEvalTwoSided if val_protocol == "v2" else ScanNetppEvalOneSided
            ds = cls(cfg.train.data_dpath, eval_json_path=eval_json_path, **common)
        collate_fn = SequenceCollator()
    elif dataset_name == "eth3d":
        if not use_3d_dataset:
            raise ValueError("ETH3D is evaluated on the 3D task only")
        ds = ETH3DEval3D(cfg.train.data_dpath, eval_json_path=eval_json_path, **common)
        collate_fn = SequenceCollator()
    elif dataset_name == "re10k":
        cls = RE10KEvalTwoSided if val_protocol == "v2" else RE10KEvalOneSided
        ds = cls(cfg.train.data_dpath, eval_json_path=eval_json_path, **common)
        collate_fn = SequenceCollator()
    else:
        raise ValueError(f"unknown dataset {dataset_name!r}")
    return torch.utils.data.DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False,
                                       num_workers=cfg.train.num_workers, collate_fn=collate_fn)


def _load_flow_model(cfg, checkpoint_path, device):
    """Flow model from its config, weights from the checkpoint (EMA weights in released files)."""
    model = build_flow_model(cfg).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = {k.replace("module.", ""): v for k, v in ckpt.get("model_state_dict", ckpt).items()}
    incompat = model.load_state_dict(state, strict=False)
    print(f"flow params {sum(p.numel() for p in model.parameters()):,}  "
          f"missing={len(incompat.missing_keys)} unexpected={len(incompat.unexpected_keys)}")
    # Loaded non-strictly only to report the counts; any mismatch is an error.
    if incompat.missing_keys or incompat.unexpected_keys:
        raise RuntimeError(f"checkpoint/architecture mismatch for {checkpoint_path}: "
                           f"missing {list(incompat.missing_keys)[:8]}, "
                           f"unexpected {list(incompat.unexpected_keys)[:8]}")
    if is_euclidean(cfg) and (not torch.isfinite(model.token_std).all() or model.token_std.abs().min() < 1e-8):
        raise RuntimeError("Euclidean checkpoint has a degenerate token_std buffer")
    return model.eval()


@torch.inference_mode()
def main(config_path: str, checkpoint_path: str, rgb_head_checkpoint_path, output_path: str,
         prediction: str, generation_steps: int, n_context_views: int, dataset_name: str = "scannetpp",
         data_dpath: str = None, eval_json_path: str = None, batch_size: int = None,
         val_protocol: str = "v1", dataset_mode: str = "high", seed: int = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Generating {prediction} on {device}: {dataset_name} {val_protocol} {dataset_mode}, "
          f"{n_context_views} context view(s), {generation_steps} steps")
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    cfg = load_config(config_path)
    cfg.dataset.mode = dataset_mode
    if data_dpath is not None:
        cfg.train.data_dpath = data_dpath
    if batch_size is not None:
        cfg.train.batch_size = batch_size

    # Frozen latent backbone, chosen by the flow model's config.
    from latent_rfm.model.encoders import build_encoder

    backbone = cfg.model.latent_backbone
    if backbone == "vggt":
        backbone_model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    else:
        from latent_rfm.model.encoders.da3 import load_da3

        backbone_model = load_da3(backbone, device=device).to(device).eval()
    encoder = build_encoder(backbone, backbone_model)

    rgb_head = None
    if prediction == "rgb":
        if rgb_head_checkpoint_path is None:
            raise ValueError("RGB predictions need an RGB head checkpoint")
        from latent_rfm.model.mae_rgb import load_mae_rgb_head

        rgb_head = load_mae_rgb_head(rgb_head_checkpoint_path, device=device).eval()

    model = _load_flow_model(cfg, checkpoint_path, device)
    loader = get_val_loader(cfg, n_context_views, val_protocol=val_protocol, dataset_name=dataset_name,
                            eval_json_path=eval_json_path, use_3d_dataset=prediction == "3d")
    if is_euclidean(cfg):
        from latent_rfm.eval.evaluator_euclidean import EvaluatorEuclidean as Evaluator
    else:
        Evaluator = EvaluatorRiemannian
    evaluator = Evaluator(model, loader, encoder, rgb_head, cfg)

    common = dict(generation_steps=generation_steps, timeshift=cfg.train.time_shift)
    if prediction == "depth":
        # RealEstate10K has no ground-truth depth: also save the backbone's depth of the target.
        evaluator.save_all_depth_maps(output_path, save_reference=dataset_name == "re10k", **common)
    elif prediction == "rgb":
        evaluator.save_all_rgb_maps(output_path, **common)
    elif prediction == "3d":
        evaluator.save_all_pointmaps(output_path, **common)
    else:
        raise ValueError(f"unknown prediction {prediction!r}")
