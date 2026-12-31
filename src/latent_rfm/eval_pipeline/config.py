"""Sweep YAML loading and grid expansion.

A sweep YAML has four sections:

- ``defaults``: ``base_pred_dir``, ``base_gt_dir``, ``results_dir`` and optionally
  ``eval_json_path``, ``seed``, ``gpus``;
- ``models``: name -> ``{config, checkpoint}``;
- ``rgb_heads``: name -> ``{checkpoint}``;
- ``sweeps``: named grids over the registries.

Unknown keys are rejected, so a typo fails loudly instead of silently running the
default. Model and head paths may be relative to the repository root.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from .runspec import RGB_HEAD_NONE, RunSpec

#: Evaluation protocols (App. C.1): one-sided (v1) and two-sided (v2) context.
PROTOCOLS = ("v1", "v2")
#: Overlap between the context and the target views (App. C.1).
OVERLAPS = ("high", "low")

_KNOWN_TOPLEVEL_KEYS = {"defaults", "models", "rgb_heads", "sweeps"}
_KNOWN_DEFAULTS_KEYS = {"base_pred_dir", "base_gt_dir", "results_dir", "eval_json_path", "gpus", "seed"}
_KNOWN_SWEEP_KEYS = {
    "metric", "dataset", "eval_protocol", "dataset_mode", "n_context_views",
    "generation_steps", "models", "rgb_heads", "batch_size", "base_gt_dir", "eval_json_path",
}
_KNOWN_MODEL_KEYS = {"config", "checkpoint"}
_KNOWN_RGB_HEAD_KEYS = {"checkpoint"}

#: Repository root (src/latent_rfm/eval_pipeline/config.py -> three levels up).
_REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass
class Defaults:
    base_pred_dir: Path
    base_gt_dir: Path
    results_dir: Path
    eval_json_path: Optional[Path] = None  # RE10K / ETH3D window list
    gpus: Optional[str] = None  # e.g. "0,1,2,3": one presave subprocess per GPU
    seed: Optional[int] = None


@dataclass
class ModelEntry:
    name: str
    config_path: Path
    checkpoint_path: Path


@dataclass
class RgbHeadEntry:
    name: str
    checkpoint_path: Optional[Path]


@dataclass
class Sweep:
    name: str
    metric: str  # "depth" | "rgb" | "both" | "3d"
    dataset: str
    eval_protocol: list[str]
    dataset_mode: list[str]  # overlaps: "high" | "low"
    n_context_views: list[int]
    generation_steps: list[int]
    models: list[str]
    rgb_heads: list[str] = field(default_factory=lambda: [RGB_HEAD_NONE])
    batch_size: dict[int, int] = field(default_factory=dict)  # generation_steps -> batch size
    base_gt_dir: Optional[Path] = None
    eval_json_path: Optional[Path] = None

    def metrics(self) -> list[str]:
        return ["depth", "rgb"] if self.metric == "both" else [self.metric]


@dataclass
class LoadedSweep:
    sweep: Sweep
    defaults: Defaults
    models: dict[str, ModelEntry]
    rgb_heads: dict[str, RgbHeadEntry]

    def base_gt_dir(self) -> Path:
        return self.sweep.base_gt_dir or self.defaults.base_gt_dir

    def eval_json_path(self) -> Optional[Path]:
        return self.sweep.eval_json_path or self.defaults.eval_json_path


def _repo_path(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (_REPO_ROOT / p).resolve()


def _check_unknown_keys(block, allowed: set, location: str, sweep_file: Path) -> None:
    if not isinstance(block, dict):
        return
    unknown = set(block) - allowed
    if unknown:
        raise ValueError(f"{sweep_file}: unknown key(s) in {location}: {sorted(unknown)}. "
                         f"Known keys: {sorted(allowed)}")


def load_sweep(sweep_file: Path | str, sweep_name: str) -> LoadedSweep:
    """Load and validate one named sweep."""
    sweep_file = Path(sweep_file)
    if not sweep_file.exists():
        raise FileNotFoundError(f"Sweep file not found: {sweep_file}")
    raw = yaml.safe_load(sweep_file.read_text())
    if not all(k in raw for k in ("defaults", "models", "sweeps")):
        raise ValueError(f"{sweep_file}: must contain 'defaults', 'models' and 'sweeps'")

    _check_unknown_keys(raw, _KNOWN_TOPLEVEL_KEYS, "top level", sweep_file)
    _check_unknown_keys(raw["defaults"], _KNOWN_DEFAULTS_KEYS, "'defaults'", sweep_file)
    for name, entry in (raw.get("models") or {}).items():
        _check_unknown_keys(entry, _KNOWN_MODEL_KEYS, f"'models.{name}'", sweep_file)
    for name, entry in (raw.get("rgb_heads") or {}).items():
        _check_unknown_keys(entry, _KNOWN_RGB_HEAD_KEYS, f"'rgb_heads.{name}'", sweep_file)
    for name, entry in (raw.get("sweeps") or {}).items():
        _check_unknown_keys(entry, _KNOWN_SWEEP_KEYS, f"'sweeps.{name}'", sweep_file)
    if sweep_name not in raw["sweeps"]:
        raise KeyError(f"Sweep '{sweep_name}' not found in {sweep_file}. "
                       f"Available: {sorted(raw['sweeps'])}")

    d = raw["defaults"]
    defaults = Defaults(
        base_pred_dir=Path(d["base_pred_dir"]),
        base_gt_dir=Path(d["base_gt_dir"]),
        results_dir=Path(d["results_dir"]),
        eval_json_path=Path(d["eval_json_path"]) if d.get("eval_json_path") else None,
        gpus=str(d["gpus"]) if d.get("gpus") is not None else None,
        seed=int(d["seed"]) if d.get("seed") is not None else None,
    )
    models = {name: ModelEntry(name, _repo_path(e["config"]), _repo_path(e["checkpoint"]))
              for name, e in (raw.get("models") or {}).items()}
    rgb_heads = {RGB_HEAD_NONE: RgbHeadEntry(RGB_HEAD_NONE, None)}
    for name, e in (raw.get("rgb_heads") or {}).items():
        ckpt = e.get("checkpoint") if isinstance(e, dict) else e
        rgb_heads[name] = RgbHeadEntry(name, _repo_path(ckpt) if ckpt else None)

    s = raw["sweeps"][sweep_name]
    metric = s.get("metric", "depth")
    if metric not in ("depth", "rgb", "both", "3d"):
        raise ValueError(f"Sweep '{sweep_name}': metric must be depth|rgb|both|3d, got {metric!r}")
    dataset = s.get("dataset", "scannetpp")
    if dataset not in ("scannetpp", "re10k", "eth3d"):
        raise ValueError(f"Sweep '{sweep_name}': unknown dataset {dataset!r}")
    if dataset == "eth3d" and metric != "3d":
        raise ValueError(f"Sweep '{sweep_name}': ETH3D is evaluated on the 3D task only (metric: 3d)")
    if dataset == "re10k" and metric == "3d":
        raise ValueError(f"Sweep '{sweep_name}': RE10K has no 3D evaluation (metric: rgb|depth|both)")
    protocols = list(s.get("eval_protocol", ["v2"]))
    if any(p not in PROTOCOLS for p in protocols):
        raise ValueError(f"Sweep '{sweep_name}': eval_protocol must be a list of {PROTOCOLS}, got {protocols}")
    overlaps = list(s.get("dataset_mode", ["high"]))
    if any(o not in OVERLAPS for o in overlaps):
        raise ValueError(f"Sweep '{sweep_name}': dataset_mode must be a list of {OVERLAPS}, got {overlaps}")
    n_context_views = [int(x) for x in s.get("n_context_views", [2])]
    if metric == "3d" and (protocols, overlaps, n_context_views) != (["v2"], ["low"], [2]):
        raise ValueError(f"Sweep '{sweep_name}': the 3D evaluation is defined for eval_protocol: [v2], "
                         f"dataset_mode: [low], n_context_views: [2] only; got {protocols}, {overlaps}, "
                         f"{n_context_views}")

    sweep = Sweep(
        name=sweep_name,
        metric=metric,
        dataset=dataset,
        eval_protocol=protocols,
        dataset_mode=overlaps,
        n_context_views=n_context_views,
        generation_steps=[int(x) for x in s.get("generation_steps", [20])],
        models=list(s["models"]),
        rgb_heads=list(s.get("rgb_heads") or [RGB_HEAD_NONE]),
        batch_size={int(k): int(v) for k, v in (s.get("batch_size") or {}).items()},
        base_gt_dir=Path(s["base_gt_dir"]) if s.get("base_gt_dir") else None,
        eval_json_path=Path(s["eval_json_path"]) if s.get("eval_json_path") else None,
    )

    missing = [m for m in sweep.models if m not in models]
    if missing:
        raise KeyError(f"Sweep '{sweep_name}' references unknown models: {missing}")
    missing = [h for h in sweep.rgb_heads if h not in rgb_heads]
    if missing:
        raise KeyError(f"Sweep '{sweep_name}' references unknown rgb_heads: {missing}")
    if metric in ("rgb", "both") and all(rgb_heads[h].checkpoint_path is None for h in sweep.rgb_heads):
        raise ValueError(f"Sweep '{sweep_name}': metric={metric!r} needs an rgb_heads entry")
    return LoadedSweep(sweep=sweep, defaults=defaults, models=models, rgb_heads=rgb_heads)


def expand_runspecs(loaded: LoadedSweep) -> list[RunSpec]:
    """One RunSpec per grid point and metric. Depth / 3D runs ignore the RGB head."""
    sw = loaded.sweep
    runs, seen = [], set()
    for protocol in sw.eval_protocol:
        for overlap in sw.dataset_mode:
            for cv in sw.n_context_views:
                for steps in sw.generation_steps:
                    for model_name in sw.models:
                        model = loaded.models[model_name]
                        for head_name in sw.rgb_heads:
                            head = loaded.rgb_heads[head_name]
                            for metric in sw.metrics():
                                if metric == "rgb" and head.checkpoint_path is None:
                                    continue
                                rgb = metric == "rgb"
                                r = RunSpec(
                                    dataset=sw.dataset,
                                    protocol=protocol,
                                    model_name=model.name,
                                    model_config_path=model.config_path,
                                    model_checkpoint_path=model.checkpoint_path,
                                    rgb_head_name=head_name if rgb else RGB_HEAD_NONE,
                                    rgb_head_checkpoint_path=head.checkpoint_path if rgb else None,
                                    overlap=overlap,
                                    n_context_views=cv,
                                    generation_steps=steps,
                                    metric=metric,
                                    batch_size=sw.batch_size.get(steps),
                                )
                                if r.to_run_id() not in seen:
                                    seen.add(r.to_run_id())
                                    runs.append(r)
    return runs
