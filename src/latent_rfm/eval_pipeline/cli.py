"""Evaluation pipeline CLI: presave -> metrics -> tables, each stage cached.

    python -m latent_rfm.eval_pipeline.cli plan    --sweep <name> --sweep-file configs/eval/example.yaml
    python -m latent_rfm.eval_pipeline.cli all     --sweep <name> --sweep-file ... --gpus 0,1
    python -m latent_rfm.eval_pipeline.cli metrics --sweep <name> --sweep-file ... --force

Subcommands: plan, presave, presave-one (worker), metrics, tables, all.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as _dt
import os
import queue as _queue
import subprocess
import sys
from pathlib import Path

from . import manifest as manifest_mod
from .config import LoadedSweep, expand_runspecs, load_sweep
from .runspec import RunSpec, metrics_json_path, table_md_path, uses_regions
from .tables import write_markdown_report

REPO_ROOT = Path(__file__).resolve().parents[3]  # src/latent_rfm/eval_pipeline/cli.py
DEFAULT_SWEEP_FILE = REPO_ROOT / "configs" / "eval" / "example.yaml"


def _resolve_sweep_file(arg: str | None) -> Path:
    if arg is None:
        return DEFAULT_SWEEP_FILE
    p = Path(arg)
    if not p.is_absolute():
        for base in (Path.cwd(), REPO_ROOT):
            if (base / p).exists():
                return (base / p).resolve()
    return p.resolve()


def _load(args) -> LoadedSweep:
    loaded = load_sweep(_resolve_sweep_file(args.sweep_file), args.sweep)
    if loaded.defaults.seed is not None:
        print(f"[seed] {loaded.defaults.seed}")
    return loaded


def cmd_plan(args) -> int:
    loaded = _load(args)
    runs = expand_runspecs(loaded)
    print(f"[plan] sweep {args.sweep}: {len(runs)} run(s)\n")
    counts = {"cached": 0, "stale": 0, "missing": 0}
    for r in runs:
        pred_dir = r.pred_dir(loaded.defaults.base_pred_dir)
        complete, reason = manifest_mod.is_complete(pred_dir, r)
        status = "cached" if complete else ("stale" if pred_dir.exists() and any(pred_dir.iterdir()) else "missing")
        counts[status] += 1
        print(f"  {status:>7}  {r.to_run_id()}    [{reason}]")
    print(f"\n[plan] {counts['cached']} cached, {counts['stale']} stale, {counts['missing']} missing")
    return 0


def cmd_presave(args) -> int:
    loaded = _load(args)
    runs = expand_runspecs(loaded)
    raw = args.gpus if args.gpus is not None else loaded.defaults.gpus
    gpus = [g.strip() for g in str(raw).split(",") if g.strip()] if raw is not None else []
    if len(gpus) > 1:
        return _presave_parallel(args, loaded, runs, gpus)

    from . import presave as presave_mod

    empty = False
    for r in runs:
        result = presave_mod.presave_one_run(r, loaded, skip_if_complete=not args.force)
        print(f"[presave] {result['status']:>9}: {result['run_id']}  ({result['reason']})")
        empty |= result["status"] == "empty"
    return 1 if empty else 0


def _presave_parallel(args, loaded: LoadedSweep, runs: list[RunSpec], gpus: list[str]) -> int:
    """One ``presave-one`` subprocess per GPU, at most ``len(gpus)`` in flight."""
    work = []
    for i, r in enumerate(runs):
        complete, reason = manifest_mod.is_complete(r.pred_dir(loaded.defaults.base_pred_dir), r)
        if complete and not args.force:
            print(f"[presave]   cached: {r.to_run_id()}  ({reason})")
        else:
            work.append((i, r))
    print(f"[presave] dispatching {len(work)} run(s) across GPU(s) {gpus}")
    if not work:
        return 0

    gpu_q: _queue.Queue[str] = _queue.Queue()
    for g in gpus:
        gpu_q.put(g)

    def run_one(idx: int, run_spec: RunSpec):
        gpu = gpu_q.get()
        try:
            cmd = [sys.executable, "-m", "latent_rfm.eval_pipeline.cli", "presave-one",
                   "--sweep-file", str(_resolve_sweep_file(args.sweep_file)), "--sweep", args.sweep,
                   "--run-index", str(idx)]
            if args.force:
                cmd.append("--force")
            print(f"[presave]   start GPU={gpu}: {run_spec.to_run_id()}", flush=True)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
            return gpu, subprocess.run(cmd, env=env, check=False).returncode
        finally:
            gpu_q.put(gpu)

    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = {pool.submit(run_one, i, r): r for i, r in work}
        for f in concurrent.futures.as_completed(futures):
            gpu, rc = f.result()
            r = futures[f]
            print(f"[presave] {'   done' if rc == 0 else ' FAILED'} GPU={gpu}: {r.to_run_id()}", flush=True)
            if rc != 0:
                failures.append(r.to_run_id())
    if failures:
        print(f"[presave] {len(failures)} run(s) failed: {failures}")
        return 1
    return 0


def cmd_presave_one(args) -> int:
    loaded = _load(args)
    runs = expand_runspecs(loaded)
    if not 0 <= args.run_index < len(runs):
        print(f"[presave-one] run_index {args.run_index} out of range [0, {len(runs)})")
        return 2
    from . import presave as presave_mod

    result = presave_mod.presave_one_run(runs[args.run_index], loaded, skip_if_complete=not args.force)
    print(f"[presave-one] {result['status']}: {result['run_id']}  ({result['reason']})")
    return 0 if result["status"] in ("completed", "skipped") else 1


def cmd_metrics(args) -> int:
    loaded = _load(args)
    from . import metrics as metrics_mod

    runs = expand_runspecs(loaded)
    for metric in loaded.sweep.metrics():
        if metric == "3d":
            print("[metrics] 3d: score the predictions with scripts/eval_scan_generation.py")
            continue
        metrics_mod.metrics_for_sweep(runs, loaded, metric, force=args.force)
    return 0


def cmd_tables(args) -> int:
    loaded = _load(args)
    sw = loaded.sweep
    date_str = _dt.date.today().isoformat()
    flavor = "visible / generated region" if uses_regions(sw.dataset) else "whole image"
    for metric in sw.metrics():
        if metric == "3d":
            continue
        json_path = metrics_json_path(loaded.defaults.results_dir, sw.name, metric)
        out_path = table_md_path(loaded.defaults.results_dir, sw.name, metric, date_str)
        if not json_path.exists():
            print(f"[tables] skip: no JSON at {json_path}")
            continue
        title = f"{sw.name} — {metric.upper()} ({flavor}) ({date_str})"
        print(f"[tables] wrote {write_markdown_report(json_path, out_path, title=title)}")
    return 0


def cmd_all(args) -> int:
    for step in (cmd_presave, cmd_metrics, cmd_tables):
        rc = step(args)
        if rc != 0:
            return rc
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--sweep-file", default=None, help=f"sweep YAML (default: {DEFAULT_SWEEP_FILE})")
    common.add_argument("--sweep", required=True, help="name of the sweep in the YAML")

    p = argparse.ArgumentParser(prog="python -m latent_rfm.eval_pipeline.cli",
                                description="presave -> metrics -> tables")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan", parents=[common], help="list runs and their cache status").set_defaults(func=cmd_plan)
    for name, func, hlp in (("presave", cmd_presave, "generate predictions for uncached runs"),
                            ("metrics", cmd_metrics, "score predictions"),
                            ("all", cmd_all, "presave -> metrics -> tables")):
        sp = sub.add_parser(name, parents=[common], help=hlp)
        sp.add_argument("--force", action="store_true", help="ignore caches")
        if name != "metrics":
            sp.add_argument("--gpus", default=None,
                            help="comma-separated GPU ids, one presave process each (default: the sweep file's)")
        sp.set_defaults(func=func)
    sp = sub.add_parser("presave-one", parents=[common], help="worker: presave run N")
    sp.add_argument("--run-index", type=int, required=True)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_presave_one)
    sub.add_parser("tables", parents=[common], help="render markdown tables").set_defaults(func=cmd_tables)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
