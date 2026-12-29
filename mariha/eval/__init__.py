"""Evaluation utilities for MariHA.

- :mod:`mariha.eval.limits` — time limits set by scene, from one participant's attempts.
- :mod:`mariha.eval.metrics` — CL metric formulas (AP, BWT, forgetting, plasticity)
  and behavioral metric aggregation.
- :mod:`mariha.eval.runner` — run a trained SAC agent on a scene, discover checkpoints.

See ``scripts/evaluate.py`` for the full CLI evaluation pipeline.
"""

from mariha.eval.limits import human_attempts, limits_by_scene, scene_limits, with_limits
from mariha.eval.metrics import attempt_rows, build_run_metadata, build_scene_metadata
from mariha.eval.runner import eval_on_scene, find_task_checkpoints, recording_name

__all__ = [
    "attempt_rows",
    "build_run_metadata",
    "build_scene_metadata",
    "eval_on_scene",
    "find_task_checkpoints",
    "human_attempts",
    "limits_by_scene",
    "recording_name",
    "scene_limits",
    "with_limits",
]
