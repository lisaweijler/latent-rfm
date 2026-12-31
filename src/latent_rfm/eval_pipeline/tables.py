"""Metric JSON -> Markdown tables.

The JSON (written by ``metrics``) holds ``{"entries": {run_id: {"metrics": {...}, ...}}}``;
run-ids are (see ``RunSpec.to_run_id``)::

    {dataset}__{protocol}__{model}__{rgb_head}__mode-{overlap}__cv{N}__steps{K}

One table per generation-step count, indexed by (Overlap, CV, RGBHead, Protocol, Model).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd
# pandas is imported lazily (only the tables stage needs it).


@dataclass
class ParsedKey:
    dataset: str
    protocol: str
    model: str
    rgb_head: str
    overlap: str
    cv: int
    steps: int


def parse_key(key: str) -> ParsedKey | None:
    """Parse a run-id; returns None if ``key`` is not one."""
    parts = key.split("__")
    if len(parts) != 7:
        return None
    dataset, protocol, model, rgb_head, overlap_f, cv_f, steps_f = parts
    if not (overlap_f.startswith("mode-") and cv_f.startswith("cv") and steps_f.startswith("steps")):
        return None
    try:
        return ParsedKey(dataset=dataset, protocol=protocol, model=model, rgb_head=rgb_head,
                         overlap=overlap_f[len("mode-"):], cv=int(cv_f[len("cv"):]),
                         steps=int(steps_f[len("steps"):]))
    except ValueError:
        return None


def build_dataframe(json_data: dict[str, Any]) -> pd.DataFrame:
    """Flat dataframe, one row per run."""
    import pandas as pd

    rows = []
    for key, entry in json_data.items():
        parsed = parse_key(key)
        metrics = entry.get("metrics") if isinstance(entry, dict) else None
        if parsed is None or not isinstance(metrics, dict):
            print(f"[tables] skipping entry {key!r}: not a run id with metrics")
            continue
        row = {"Overlap": parsed.overlap, "CV": parsed.cv, "Model": parsed.model,
               "Steps": parsed.steps, "RGBHead": parsed.rgb_head, "Protocol": parsed.protocol}
        row.update(metrics)
        rows.append(row)
    return pd.DataFrame(rows)


def format_markdown_tables(df: pd.DataFrame) -> dict[int, str]:
    """One markdown table per Steps value, rounded to three decimals: ``{steps: table}``."""
    if df.empty:
        return {}
    index_cols = ["Overlap", "CV", "RGBHead", "Protocol", "Model"]
    metric_cols = [c for c in df.columns if c not in index_cols + ["Steps"]]

    out: dict[int, str] = {}
    for step_count in sorted(df["Steps"].unique()):
        df_step = df[df["Steps"] == step_count].drop(columns=["Steps"])
        df_step = df_step.set_index(index_cols).sort_index()[metric_cols].round(3)
        out[int(step_count)] = df_step.to_markdown(floatfmt=".3f")
    return out


def render_markdown_report(json_path: Path | str, title: str) -> str:
    """Read a metric JSON and render a Markdown report with one ``## Steps K`` section per step count."""
    with open(json_path, "r") as f:
        data = json.load(f)["entries"]
    tables = format_markdown_tables(build_dataframe(data))

    lines = [f"# {title}", "", f"_Source: `{json_path}`_", ""]
    if not tables:
        lines.append("_(no parseable entries found)_")
        return "\n".join(lines)
    for step_count, table_md in tables.items():
        lines += [f"## Steps {step_count}", "", table_md, ""]
    return "\n".join(lines)


def write_markdown_report(json_path: Path | str, out_path: Path | str, title: str) -> Path:
    """Render a markdown report and write it to ``out_path``."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_markdown_report(json_path, title))
    return out_path
