"""Sweep-driven evaluation pipeline: presave -> metrics -> tables.

One sweep YAML declares the grid; each stage is cached independently, so changing a metric
never requires re-generating.

Entry point: ``python -m latent_rfm.eval_pipeline.cli``.
"""
