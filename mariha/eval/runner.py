"""Evaluation runner: execute a trained agent on a single scene.

``eval_on_scene`` runs the agent's deterministic (greedy) policy for
``n_episodes`` and returns the mean cumulative return plus per-episode
behavioral statistics (``EpisodeStats``).

The eval env is built via ``make_scene_env`` from the same wrapper pipeline
used during training, so observations and action spaces are identical.

The ``agent`` argument accepts any ``BenchmarkAgent`` implementation —
SAC, DDQN, PPO, MuZero, RandomAgent, or any custom agent.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from mariha.curriculum.episode import EpisodeSpec
from mariha.env.continual import make_scene_env
from mariha.env.scenario_gen import load_metadata
from mariha.env.base import SCENARIOS_DIR

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_episode_stats(env) -> Optional[Dict]:
    """Traverse the wrapper chain to reach ``SceneEnv.episode_stats``."""
    inner = env
    while hasattr(inner, "_env"):
        inner = inner._env
    stats = getattr(inner, "episode_stats", None)
    return stats.to_dict() if stats is not None else None


def recording_name(spec) -> Path:
    """Where the recording of a clip goes, inside a folder laid out like ``mario.scenes``.

    The file name is the one of ``scripts/generate_model_bk2.py``:
    ``sub-01/ses-001/gamelogs/sub-01_ses-001_task-mario_run-01_level-w1l1_scene-0_clip-XXXX.bk2``.
    """
    level, scene = spec.scene_id.rsplit("s", 1)
    name = (
        f"{spec.subject}_{spec.session}_task-mario_run-{spec.run_number:02d}"
        f"_level-{level}_scene-{int(scene)}_clip-{spec.clip_code}.bk2"
    )
    return Path(spec.subject) / spec.session / "gamelogs" / name


def _keep_recording(env, scratch: Path, target: Path) -> None:
    """Close the movie of the attempt that just ended and move it to ``target``."""
    env.unwrapped.stop_record()
    movies = list(scratch.glob("*.bk2"))
    if len(movies) != 1:
        raise RuntimeError(f"expected one recording for {target.name}, found {len(movies)}")
    target.parent.mkdir(parents=True, exist_ok=True)
    # An earlier recording may be a link into a git annex: replace the link, not
    # the file it points to.
    target.unlink(missing_ok=True)
    shutil.move(str(movies[0]), str(target))


# ---------------------------------------------------------------------------
# Core eval function
# ---------------------------------------------------------------------------


def eval_on_scene(
    agent,
    scene_id: str,
    eval_spec: Union[EpisodeSpec, Sequence[EpisodeSpec]],
    run_ids: List[str],
    n_episodes: int = 5,
    render_mode: Optional[str] = None,
    scenarios_dir: Path = SCENARIOS_DIR,
    run_id: Optional[str] = None,
    record_dir: Optional[Path] = None,
    end_on_death: bool = False,
) -> Tuple[float, List[Dict]]:
    """Run the greedy policy on a single scene.

    Args:
        agent: A :class:`~mariha.benchmark.agent.BenchmarkAgent` instance.
        scene_id: Scene identifier, e.g. ``'w1l1s0'``. Drives the emulator.
        eval_spec: An :class:`~mariha.curriculum.episode.EpisodeSpec`
            describing the starting state file and step budget, or a sequence
            of them, one per episode (see :mod:`mariha.eval.spawns`).
        run_ids: Canonical ordered list of all run IDs (task one-hot index).
        n_episodes: Number of episodes to run.
        render_mode: Passed through to the env (``None`` = headless).
        scenarios_dir: Directory containing ``scenes_metadata.json``.
        run_id: Task (run) identifier to tag the eval env with. Defaults to
            ``eval_spec.run_id`` — the run the clip belongs to (the first clip
            of a sequence). It is the same for every episode.
        record_dir: If set, every episode is recorded as one ``.bk2``, in
            ``{record_dir}/try-{n}/`` under the name of :func:`recording_name`.
            An existing recording is replaced. ``None`` (default) records nothing.
        end_on_death: End an episode at the first sign of a death, instead of
            when the counter of lives drops (default).

    Returns:
        A tuple ``(mean_return, stats_list)`` where ``stats_list`` is a list
        of dicts from ``EpisodeStats.to_dict()``, one per episode.
    """
    scene_meta = load_metadata(scenarios_dir)
    if scene_id not in scene_meta:
        raise ValueError(
            f"Scene '{scene_id}' not found in metadata. "
            "Run `mariha-generate-scenarios` first."
        )
    exit_point = scene_meta[scene_id]["exit_point"]
    specs = [eval_spec] * n_episodes if isinstance(eval_spec, EpisodeSpec) else list(eval_spec)
    if len(specs) != n_episodes:
        raise ValueError(f"{len(specs)} episode specs for {n_episodes} episodes.")
    if run_id is None and specs:
        run_id = specs[0].run_id

    # The emulator writes its movies in a scratch folder; finished ones are moved.
    scratch = Path(tempfile.mkdtemp(prefix="mariha-bk2-")) if record_dir else None

    env = make_scene_env(
        scene_id=scene_id,
        exit_point=exit_point,
        run_id=run_id,
        run_ids=run_ids,
        render_mode=render_mode,
        scenarios_dir=scenarios_dir,
        end_on_death=end_on_death,
    )

    returns: List[float] = []
    stats_list: List[Dict] = []

    try:
        for ep, spec in enumerate(specs):
            if scratch is not None:
                # Stopping a recording also disarms the emulator: arm it each time.
                env.unwrapped.auto_record(str(scratch))
            obs, info = env.reset(episode_spec=spec)
            one_hot = info["task_one_hot"]
            ep_return = 0.0
            done = False

            while not done:
                action = agent.get_action(obs, one_hot, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_return += reward
                done = terminated or truncated

            if record_dir is not None:
                _keep_recording(
                    env, scratch, Path(record_dir) / f"try-{ep}" / recording_name(spec)
                )

            returns.append(ep_return)
            ep_stats = _get_episode_stats(env)
            if ep_stats is not None:
                stats_list.append(ep_stats)

            logger.debug(
                "Scene %s  ep %d/%d  return=%.2f  cleared=%s",
                scene_id,
                ep + 1,
                n_episodes,
                ep_return,
                ep_stats.get("cleared", "?") if ep_stats else "?",
            )
    finally:
        if scratch is not None:
            env.unwrapped.stop_record()
        env.close()
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)

    mean_return = float(np.mean(returns)) if returns else 0.0
    return mean_return, stats_list


# ---------------------------------------------------------------------------
# Checkpoint discovery
# ---------------------------------------------------------------------------


def find_task_checkpoints(
    checkpoint_base: Path,
    run_prefix: str,
) -> Dict[int, Path]:
    """Discover per-task checkpoint directories for a run.

    Looks for directories matching ``{checkpoint_base}/{run_prefix}_task{k}``.

    Args:
        checkpoint_base: Directory containing all checkpoint dirs (e.g.
            ``experiments/checkpoints/ewc``).
        run_prefix: The timestamp + seed string, e.g. ``20260322_120000_seed0``.

    Returns:
        Dict mapping task index → checkpoint directory path.
    """
    result: Dict[int, Path] = {}
    for d in sorted(checkpoint_base.iterdir()):
        if not d.is_dir():
            continue
        name = d.name
        if not name.startswith(run_prefix + "_task"):
            continue
        suffix = name[len(run_prefix) + len("_task"):]
        try:
            task_idx = int(suffix)
        except ValueError:
            continue
        result[task_idx] = d
    return result
