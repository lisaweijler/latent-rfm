"""Generate the predictions of one run and write its manifest."""

from __future__ import annotations

from . import integrity
from . import manifest as manifest_mod
from .config import LoadedSweep
from .runspec import RunSpec


def presave_one_run(run_spec: RunSpec, loaded: LoadedSweep, skip_if_complete: bool = True) -> dict:
    """Generate the predictions of one run unless they are already complete.

    Returns ``{"run_id", "status": "skipped" | "completed" | "empty", "reason"}``.
    """
    run_id = run_spec.to_run_id()
    pred_dir = run_spec.pred_dir(loaded.defaults.base_pred_dir)
    if skip_if_complete:
        complete, reason = manifest_mod.is_complete(pred_dir, run_spec)
        if complete:
            return {"run_id": run_id, "status": "skipped", "reason": reason}

    eval_json = loaded.eval_json_path()
    print(f"[presave] running {run_id} -> {pred_dir}")
    from latent_rfm.eval import predict  # heavy import: only when generating

    predict.main(
        config_path=str(run_spec.model_config_path),
        checkpoint_path=str(run_spec.model_checkpoint_path),
        rgb_head_checkpoint_path=(str(run_spec.rgb_head_checkpoint_path)
                                  if run_spec.rgb_head_checkpoint_path else None),
        output_path=str(pred_dir),
        prediction=run_spec.metric,
        generation_steps=run_spec.generation_steps,
        n_context_views=run_spec.n_context_views,
        dataset_name=run_spec.dataset,
        data_dpath=str(loaded.base_gt_dir()),
        eval_json_path=str(eval_json) if eval_json is not None else None,
        batch_size=run_spec.batch_size,
        val_protocol=run_spec.protocol,
        dataset_mode=run_spec.overlap,
        seed=loaded.defaults.seed,
    )

    if run_spec.metric == "rgb":
        # A run that fails the check (see integrity.py) gets no manifest: it is renamed aside
        # and has to be generated again.
        scan = integrity.scan_rgb_predictions(pred_dir)
        if scan["corrupt"]:
            dest = integrity.quarantine(pred_dir)
            raise RuntimeError(
                f"presave produced corrupt RGB predictions: {run_id}\n"
                f"  blockiness mean={scan['mean']:.2f} max={scan['max']:.2f}, {scan['frac_over']:.0%} "
                f"of {scan['n_sampled']} sampled frames over {integrity.BLOCKY_THRESHOLD}; "
                f"{scan['dup_tiles']:.0%} duplicated tiles.\n"
                f"  moved to: {dest}\n  Generate this run again on its own.")
        if scan["corrupt"] is False:
            print(f"[presave]   integrity ok: blockiness mean={scan['mean']:.2f} "
                  f"max={scan['max']:.2f} over {scan['n_sampled']} frames")

    n = manifest_mod.count_pred_npy(pred_dir, run_spec)
    manifest_mod.write_manifest(pred_dir, run_spec, n)
    return {"run_id": run_id, "status": "completed" if n > 0 else "empty", "reason": f"{n} prediction files"}
