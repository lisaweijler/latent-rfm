# Checkpoints

Hosted at <https://huggingface.co/lisaweijler/latent-rfm>, licence CC BY-NC 4.0.

Inference weights only: the EMA weights of each model plus its training config. They are
enough to generate and evaluate; they cannot resume training (no optimizer state).

| file | model | config | size |
|---|---|---|---|
| `riemannian.pt` | Riemannian flow model, VGGT latent (main model) | `configs/train/riemannian.yaml` | 480 MB |
| `da3.pt` | Riemannian flow model, Depth Anything 3 latent (Tab. D.2) | `configs/train/da3.yaml` | 480 MB |
| `rgb_head_vitb.pt` | RGB decoder for VGGT tokens (App. B.1) | `configs/train/rgb_head.yaml` | 371 MB |

Flow models: 120,060,544 parameters. Keys: `model_state_dict` (EMA weights), `cfg`.
RGB head: keys `ema_model_state_dict`, `mae_decoder_config`, `cfg`.

The frozen backbones are not included; VGGT-1B and Depth Anything 3 download their own
weights from the Hugging Face hub on first use.

## sha256

```
e49853acd33eab98a983a8d11760a449e69f6e4dcabf9426bc7be0d65ce07012  riemannian.pt
bf1d6efe708683b8d0fb746191ef846c75fff6326210126b46fecbf45d4bfbf2  da3.pt
38b7892efa44f4c3e6fd65daf72f9e2fba728ec49c93e98f31c7d5f926a19144  rgb_head_vitb.pt
```
