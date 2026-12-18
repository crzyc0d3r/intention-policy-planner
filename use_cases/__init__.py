"""Practical scenarios built on the intention planner.

Each module exposes ``SLUG``, ``TITLE``, ``SUMMARY`` and a ``run()`` function
that returns plain JSON-serializable data. Run them all with
``python -m use_cases`` (add ``--json`` for machine-readable output).
"""
from . import partition_backfill, patch_runbook

USE_CASES = (partition_backfill, patch_runbook)


def run_all():
    """Run every scenario with its default fixture."""
    return {"use_cases": [module.run() for module in USE_CASES]}
