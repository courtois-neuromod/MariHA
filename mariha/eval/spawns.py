"""Which clips of the participant an agent starts from when it is scored on a scene.

A clip gives an attempt its start state (its *spawn*): where Mario is, how fast he goes,
his power-up, the enemies around him. By default every attempt at a scene starts from the
first clip of the participant there, so the attempts differ only by what the agent does.
With ``spread`` each attempt has its own clip.

Nothing is drawn at random: the choice depends only on the clips and on the number of
attempts, so that every agent and every checkpoint starts from the same states.
"""

from __future__ import annotations

from typing import Dict, Iterable, List

from mariha.curriculum.episode import EpisodeSpec

SPAWNS = ("first", "spread")


def spawns_by_scene(
    specs: Iterable[EpisodeSpec], n_episodes: int, spawns: str = "first"
) -> Dict[str, List[EpisodeSpec]]:
    """The clip that each attempt starts from, for every scene.

    Args:
        specs: The clips of one subject, in the order they were played.
        n_episodes: Number of attempts at each scene.
        spawns: ``first``, the first clip of the scene for every attempt; or
            ``spread``, clips spaced evenly over those of the scene, in order: the
            middle one of each of ``n_episodes`` equal parts. A scene with fewer clips
            than attempts uses each of them more than once.

    Returns:
        ``{scene_id: [spec of attempt 0, spec of attempt 1, ...]}``.
    """
    if spawns not in SPAWNS:
        raise ValueError(f"unknown spawns: {spawns!r} (expected one of {SPAWNS})")
    by_scene: Dict[str, List[EpisodeSpec]] = {}
    for spec in specs:
        by_scene.setdefault(spec.scene_id, []).append(spec)
    if spawns == "first":
        return {scene: [clips[0]] * n_episodes for scene, clips in by_scene.items()}
    return {
        scene: [
            clips[(2 * attempt + 1) * len(clips) // (2 * n_episodes)]
            for attempt in range(n_episodes)
        ]
        for scene, clips in by_scene.items()
    }
