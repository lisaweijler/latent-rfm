"""Run specification: one point of an evaluation grid.

A ``RunSpec`` fixes everything that varies across a sweep: model, RGB head, dataset,
protocol, overlap, number of context views and number of generation steps. It maps to a
run id (the key in the consolidated metrics JSON) and a prediction directory under
``base_pred_dir``:

    {dataset}/pred_depth/{protocol}/{model}/{overlap}/context_views_{N}/generation_steps_{K}
    {dataset}/pred_rgb/{protocol}/{model}/{rgb_head}/{overlap}/context_views_{N}/generation_steps_{K}
    {dataset}/pred_3d/{protocol}/{model}/{overlap}/context_views_{N}/generation_steps_{K}

Depth and point-map predictions do not depend on the RGB head; RGB predictions do.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Optional

Metric = Literal["depth", "rgb", "3d"]

RGB_HEAD_NONE = "none"

#: Datasets with ground-truth depth are scored split into visible / generated region
#: (App. C.4); RealEstate10K, which has none, on the whole image.
REGIONS_DATASETS = ("scannetpp",)


def uses_regions(dataset: str) -> bool:
    return dataset in REGIONS_DATASETS


@dataclass(frozen=True)
class RunSpec:
    dataset: str  # "scannetpp" | "re10k" | "eth3d"
    protocol: str  # "v1" (one-sided) | "v2" (two-sided)
    model_name: str
    model_config_path: Path
    model_checkpoint_path: Path
    rgb_head_name: str  # "none" for depth / 3d runs
    rgb_head_checkpoint_path: Optional[Path]
    overlap: str  # between the context and the target views: "high" | "low"
    n_context_views: int
    generation_steps: int
    metric: Metric
    batch_size: Optional[int] = None

    def to_run_id(self) -> str:
        return (
            f"{self.dataset}__{self.protocol}__{self.model_name}__{self.rgb_head_name}__"
            f"mode-{self.overlap}__cv{self.n_context_views}__steps{self.generation_steps}"
        )

    def pred_subdir(self) -> Path:
        path = Path(self.dataset) / f"pred_{self.metric}" / self.protocol / self.model_name
        if self.metric == "rgb":
            path = path / self.rgb_head_name
        return path / self.overlap / f"context_views_{self.n_context_views}" / f"generation_steps_{self.generation_steps}"

    def pred_dir(self, base_pred_dir: Path) -> Path:
        return Path(base_pred_dir) / self.pred_subdir()

    def to_dict(self) -> dict:
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self).items()}


def metrics_json_path(results_dir: Path, sweep_name: str, metric: Metric) -> Path:
    """Consolidated metrics JSON of one sweep and metric."""
    return Path(results_dir) / "tables" / f"{sweep_name}_{metric}_metrics.json"


def table_md_path(results_dir: Path, sweep_name: str, metric: Metric, date_str: str) -> Path:
    """Markdown table rendered from ``metrics_json_path``."""
    return Path(results_dir) / "tables" / f"{sweep_name}_{metric}_{date_str}.md"
