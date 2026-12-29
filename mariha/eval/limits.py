"""Time limits set by scene, from the attempts that one participant completed.

By default an attempt is cut at the time the participant took on that very clip
(``EpisodeSpec.max_steps``), so an agent that is a little slower counts as failing.
Here the limit belongs to the scene instead: a multiple of a quantile of the durations
of the attempts that the same participant completed there. Nothing is pooled across
participants, and nothing is played.

Usage::

    attempts = human_attempts(scenes_root, "sub-01")
    table = scene_limits(attempts, quantile=0.95, multiplier=3)
    specs = with_limits(specs, limits_by_scene(table))
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Dict, Iterable, List, Mapping

import numpy as np
import pandas as pd

from mariha.curriculum.episode import EpisodeSpec


def human_attempts(scenes_root: Path, subject: str) -> pd.DataFrame:
    """Every attempt of one participant, whether or not its ``.state`` file is there.

    Args:
        scenes_root: Root of the ``mario.scenes`` dataset.
        subject: Subject identifier, e.g. ``'sub-01'``.

    Returns:
        One row per attempt: ``scene_id``, ``outcome`` and ``frames``.

    Raises:
        FileNotFoundError: If any events table is missing (a link to absent content
            included). A limit computed from half of the attempts would look just
            like a good one.
    """
    paths = sorted(Path(scenes_root).glob(f"{subject}/ses-*/func/*_desc-scenes_events.tsv"))
    missing = [path for path in paths if not path.exists()]
    if missing or not paths:
        raise FileNotFoundError(
            f"{len(missing) or 'all'} events table(s) of {subject} are not on this "
            f"machine: run `datalad get {subject}/ses-*/func` in {scenes_root}."
        )
    attempts = []
    for path in paths:
        table = pd.read_csv(path, sep="\t", dtype={"clip_code": str})
        table = table[(table["trial_type"] == "scene") & table["clip_code"].notna()]
        attempts.append(
            pd.DataFrame(
                {
                    "scene_id": table["scene_id"],
                    "outcome": table["outcome"],
                    "frames": (table["frame_stop"] - table["frame_start"]).astype(int),
                }
            )
        )
    return pd.concat(attempts, ignore_index=True)


def scene_limits(attempts: pd.DataFrame, quantile: float, multiplier: float) -> pd.DataFrame:
    """The limit of each scene, and the completed attempts it comes from.

    Args:
        attempts: The table of :func:`human_attempts`.
        quantile: Quantile of the durations of the completed attempts, in [0, 1].
        multiplier: The limit is this many times the quantile, rounded up.

    Returns:
        One row per scene; ``limit_frames`` is the limit, in game frames.

    Raises:
        ValueError: If the participant never completed one of the scenes.
    """
    completed = attempts[attempts["outcome"] == "completed"]
    frames = completed.groupby("scene_id")["frames"]
    table = pd.DataFrame(
        {
            "completed_attempts": frames.size(),
            "median_frames": frames.median(),
            "quantile_frames": frames.quantile(quantile),
            "slowest_frames": frames.max(),
        }
    )
    table["quantile"], table["multiplier"] = quantile, multiplier
    table["limit_frames"] = np.ceil(multiplier * table["quantile_frames"]).astype(int)
    never = sorted(set(attempts["scene_id"]) - set(table.index))
    if never:
        raise ValueError(f"no completed human attempt, so no limit, for: {', '.join(never)}")
    return table.reset_index()


def limits_by_scene(table: pd.DataFrame) -> Dict[str, int]:
    """``{scene_id: limit in frames}``, from the table of :func:`scene_limits`."""
    return {scene: int(n) for scene, n in zip(table["scene_id"], table["limit_frames"])}


def with_limits(specs: Iterable[EpisodeSpec], limits: Mapping[str, int]) -> List[EpisodeSpec]:
    """Copies of the episode specs, each with the limit of its scene.

    Args:
        specs: Episode specs, left untouched: their ``max_steps`` is still the time
            the participant took.
        limits: Frames by scene.

    Raises:
        KeyError: If a scene has no limit.
    """
    limited = []
    for spec in specs:
        if spec.scene_id not in limits:
            raise KeyError(f"no limit for scene {spec.scene_id}")
        limited.append(dataclasses.replace(spec, max_steps=int(limits[spec.scene_id])))
    return limited
