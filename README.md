# Latent Riemannian Flow Matching for Geometry-Grounded 3D Foundation Models

**NeurIPS 2026**

Lisa Weijler<sup>1</sup>, Irene Ballester<sup>1</sup>, Guofeng Mei<sup>2</sup>, Tolga Birdal<sup>3</sup>, Pedro Hermosilla<sup>1</sup>

<sup>1</sup>TU Wien &nbsp; <sup>2</sup>Fondazione Bruno Kessler &nbsp; <sup>3</sup>Imperial College London

[[Paper]](https://arxiv.org/abs/2607.19120) &nbsp; [[Project page]](https://lisaweijler.github.io/geometry-grounded-rfm/) &nbsp; [[Weights]](https://huggingface.co/lisaweijler/latent-rfm)

<p align="center"><img src="assets/teaser.png" width="100%" alt="From one unposed context view, two generated completions of the scene"></p>

Official code for generating novel views as latent tokens of a frozen geometric foundation
model (VGGT, or Depth Anything 3) with Riemannian flow matching on the product of
hyperspheres those tokens live on. Depth and point maps are read out with the backbone's own
frozen heads; RGB with a separately trained decoder.

<p align="center"><img src="assets/method.png" width="85%" alt="Method overview"></p>

## Contents

- [Installation](#installation)
- [Checkpoints](#checkpoints)
- [Data](#data)
- [Evaluation](#evaluation)
- [Training](#training)
- [Repository layout](#repository-layout)
- [Citation](#citation)
- [License and acknowledgements](#license-and-acknowledgements)

## Installation

Tested with Python 3.10, PyTorch 2.3.1 and CUDA 12.1 on NVIDIA A6000 / H100 GPUs.

```bash
git clone https://github.com/lisaweijler/latent-rfm && cd latent-rfm

# 1. Environment (PyTorch 2.3.1 + CUDA 12.1 wheels and pinned dependencies)
conda env create -f environment.yml
conda activate latent-rfm

# 2. VGGT, pinned to the commit we used
git clone https://github.com/facebookresearch/vggt third_party/vggt
git -C third_party/vggt checkout e56963328b7476e615ce8dda9164d381f8dc07a3
pip install --no-deps -e third_party/vggt

# 3. This package
pip install --no-deps -e .
```

VGGT-1B weights are downloaded from the Hugging Face hub on first use.

**Depth Anything 3** (only for the DA3 model, Appendix D.2):

```bash
git clone https://github.com/ByteDance-Seed/Depth-Anything-3 third_party/Depth-Anything-3
git -C third_party/Depth-Anything-3 checkout ed6989a23cd389e975ed9f7cbd7385396e6d867e
export PYTHONPATH=$PWD/third_party/Depth-Anything-3/src:$PYTHONPATH
```

**Optional:** `pip install -r requirements-3d.txt` for the 3D scan generation evaluation.

## Checkpoints

| model | file | paper |
|---|---|---|
| Riemannian flow model, VGGT latent | `riemannian.pt` | main results |
| Riemannian flow model, Depth Anything 3 latent | `da3.pt` | Tab. D.2 |
| RGB decoder for VGGT tokens | `rgb_head_vitb.pt` | App. B.1 |

```bash
checkpoints/fetch_checkpoints.sh   # downloads from huggingface.co/lisaweijler/latent-rfm and checks sha256
```

EMA weights only (~0.5 GB each). Sizes and hashes: [checkpoints/MANIFEST.md](checkpoints/MANIFEST.md).

## Data

We train on the training splits of **ScanNet++** and **RealEstate10K** and evaluate on the
ScanNet++ validation split, the RealEstate10K test split and, out of distribution, the
**ETH3D** high-resolution multi-view training split. Every script below takes its paths as
arguments.

### ScanNet++

1. **Download** the data (`SPP=/path/to/scannetpp`): request access at
   [kaldir.vc.in.tum.de/scannetpp](https://kaldir.vc.in.tum.de/scannetpp/) and use the official
   download script that comes with it. We use the splits `nvs_sem_train` and `nvs_sem_val` and
   these assets (`default_assets` in the download config):

   ```
   dslr_resized_undistorted_dir, dslr_nerfstudio_transform_undistorted_path, scan_mesh_path
   ```

   i.e. the undistorted DSLR frames and their poses, and the scan meshes (for rendering depth).

2. **Render ground-truth depth** for the validation scenes from the scan mesh, for the
   undistorted DSLR frames. This needs [renderpy](https://github.com/liu115/renderpy), the
   renderer of the ScanNet++ toolkit:

   ```bash
   python preprocess/scannetpp_render_depth.py --input_dir $SPP
   ```

   It writes `data/<scene>/dslr/render_depth_undistorted/<frame>.png` (16-bit PNG, millimetres,
   0 = no surface).

3. **Subsample** every scene to 150 equidistant frames. Frame indices in the evaluation splits
   refer to this subsampled sequence.

   ```bash
   OUT=/path/to/scannetpp_subsampled
   python preprocess/scannetpp_subsample.py --input_dir $SPP --output_dir $OUT
   ```

   Each scene then contains `color/frame_XXXX.jpg`, `depth/frame_XXXX.png` (validation only),
   `pose/frame_XXXX.txt` (camera-to-world) and `intrinsic/`; the ScanNet++ scene lists are
   copied to `$OUT/splits/`.


### RealEstate10K

We start from the `.torch` shards of the preprocessed release used by
[pixelSplat](https://github.com/dcharatan/pixelsplat#acquiring-datasets). Training uses a
chunked format, evaluation a per-scene folder format:

```bash
python preprocess/convert_re10k_to_chunks.py --input_dir /path/to/re10k_torch --output_dir /path/to/re10k_chunks --split both
python preprocess/convert_re10k.py --input_dir /path/to/re10k_torch --output_dir /path/to/re10k_test_scenes \
    --split test --min_frames 50 --max_frames 150
```

Keep `--min_frames 50 --max_frames 150`: the frame indices in
`data/splits/re10k_eval_v*.json` refer to the resulting sequences. The scenes are written to
`/path/to/re10k_test_scenes/test/`, which is the `base_gt_dir` of the RealEstate10K sweeps;
`/path/to/re10k_chunks` is `train.re10k_data_dpath`.

### ETH3D

Used only for the 3D scan generation evaluation. Download from
[eth3d.net](https://www.eth3d.net/datasets), for the *high-resolution multi-view training*
scenes, `multi_view_training_dslr_jpg.7z`, `multi_view_training_dslr_undistorted.7z` and the
ground-truth depth `<scene>_dslr_depth.7z` of every scene, extract them all into one folder
`/path/to/eth3d` (giving `/path/to/eth3d/<scene>/...`) and convert to the per-scene folder format:

```bash
python preprocess/convert_eth3d.py --input_root /path/to/eth3d \
    --undistorted_reference_root /path/to/eth3d --output_root /path/to/eth3d_folders --split test
```

### Evaluation splits

`data/splits/` fixes which context/target windows are scored; the datasets read it from there.
In the sweep files:

| paper | sweep key |
|---|---|
| one-sided / two-sided | `eval_protocol: v1` / `v2` |
| high overlap / low overlap | `dataset_mode: high` / `low` |
| N context views | `n_context_views: N` |

| file | dataset | protocol |
|---|---|---|
| `scannetpp_eval_v1.json`, `scannetpp_eval_v2.json` | ScanNet++ (50 val scenes) | one-sided, two-sided |
| `re10k_eval_v1.json`, `re10k_eval_v2.json` | RealEstate10K (50 test scenes) | one-sided, two-sided |
| `eth3d_eval_3d.json` | ETH3D (13 scenes) | two-sided, two context views, one window per scene |

The frame indices refer to the subsampled sequences produced by the preprocessing above; how
the windows and overlap regimes were chosen is described in Appendix C of the paper.

## Evaluation

Evaluation runs through one sweep-driven CLI with three cached stages: **presave** runs the flow
model and writes predictions, **metrics** scores them, **tables** writes markdown. Changing a
metric never requires re-generating; scores are cached per run, so after changing metric
code run `metrics --force`.

```bash
CLI="python -m latent_rfm.eval_pipeline.cli"
$CLI plan --sweep scannetpp_one_sided --sweep-file configs/eval/example.yaml   # dry run
$CLI all  --sweep scannetpp_one_sided --sweep-file configs/eval/example.yaml --gpus 0,1
```

`configs/eval/example.yaml` holds the sweeps for Tables 1, 2, 3, D.2 and D.4. Set `base_pred_dir`,
`base_gt_dir` and `results_dir` in it first. Results land in `{results_dir}/tables/`.

Generation is seeded (seed 42 by default); numbers can vary slightly across hardware, seeds
and batch sizes. The seed is not part of the cache paths, so use a separate `base_pred_dir` and
`results_dir` per seed.

### 3D scan generation (Tab. 1b)

Generate the 3D predictions with the pipeline (`presave` only), then score them:

```bash
$CLI presave --sweep scan3d_scannetpp --sweep-file configs/eval/example.yaml
python scripts/eval_scan_generation.py --dataset scannetpp --config configs/train/riemannian.yaml \
    --gt-root /path/to/scannetpp_subsampled \
    --pred-dir <base_pred_dir>/scannetpp/pred_3d/v2/riemannian/low/context_views_2/generation_steps_20 \
    --out results/scan_scannetpp.json
```

For ETH3D use `--sweep scan3d_eth3d` and `--dataset eth3d --gt-root /path/to/eth3d_folders/test`
(windows from `data/splits/eth3d_eval_3d.json`). Distances are in centimetres; the protocol is
described in `src/latent_rfm/eval/scan_generation.py` and Appendix C.3.

## Training

Set the dataset paths in the config first. The released flow models were trained on 4 nodes
with 4 H100 GPUs each (16 processes, `train.batch_size: 16` per process, global batch 256) under
SLURM; the RGB decoder on one node with 4 GPUs.

```bash
# flow models: the config selects the model. Inside a SLURM allocation with
# --nodes=4 --ntasks-per-node=4 --gres=gpu:4:
export MASTER_ADDR=$(scontrol show hostname "$SLURM_NODELIST" | head -n 1) MASTER_PORT=29500
srun python scripts/train.py --config configs/train/riemannian.yaml --output_dir runs/riemannian
srun python scripts/train.py --config configs/train/da3.yaml        --output_dir runs/da3

# Euclidean ablation: compute the latent statistics first, then set train.token_stats_path
python scripts/precompute_token_stats_euclidean.py --config configs/train/euclidean.yaml --output token_stats.pt
srun python scripts/train.py --config configs/train/euclidean.yaml --output_dir runs/euclidean

# RGB decoder; its discriminator uses the DINO ViT-S/8 weights
wget https://dl.fbaipublicfiles.com/dino/dino_deitsmall8_pretrain/dino_deitsmall8_pretrain.pth
torchrun --nproc_per_node=4 scripts/train_rgb_head.py --config configs/train/rgb_head.yaml --output_dir runs/rgb_head
```

On a single node, `torchrun --nproc_per_node=<GPUs> scripts/train.py ...` works the same way;
`train.batch_size` is per process, so adjust it to keep the global batch.

Set `mae_rgb.dino_ckpt_path` in `configs/train/rgb_head.yaml` to the downloaded file.
`--checkpoint runs/<name>/step_N.pt` resumes a run at that step.

## Repository layout

```
src/latent_rfm/      the package
  model/             flow networks, RGB decoder, VGGT / DA3 encoder adapters (decode through the stock VGGT / DA3 heads)
  manifolds/         product of spheres
  engine/            trainers
  train/             training entry points and data loaders
  data/              ScanNet++, RealEstate10K, ETH3D datasets
  eval/              generation backend, metrics, common grid, visibility masks
  eval_pipeline/     presave -> metrics -> tables CLI
scripts/             training, token statistics, 3D scan evaluation
configs/train/       configs of the released models
configs/eval/        sweep files
preprocess/          dataset conversion, depth rendering, subsampling
data/splits/         evaluation windows
checkpoints/         manifest and download script
third_party/         checkouts of VGGT and Depth Anything 3
assets/              README figures
```

## Citation

```bibtex
@inproceedings{weijler2026latentrfm,
  title     = {Latent Riemannian Flow Matching for Geometry-Grounded 3D Foundation Models},
  author    = {Weijler, Lisa and Ballester, Irene and Mei, Guofeng and Birdal, Tolga and Hermosilla, Pedro},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License and acknowledgements

Code: MIT, see [LICENSE](LICENSE), except `src/latent_rfm/engine/ema.py`, which is adapted from
[flow_matching](https://github.com/facebookresearch/flow_matching) and remains under CC BY-NC 4.0
(see its header). The released weights are under CC BY-NC 4.0, like the VGGT-1B and
Depth Anything 3 (Large) weights they build on. This work builds on
[VGGT](https://github.com/facebookresearch/vggt) and
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), which keep their own
licenses. The RGB decoder and its discriminator follow the design of GLD. The point-cloud
metrics in `src/latent_rfm/eval/scan_generation.py` (Umeyama alignment, voxel + farthest-point
subsampling, Chamfer) follow the evaluation utilities of Gen3R (`gen3r/utils/eval_utils.py`).
