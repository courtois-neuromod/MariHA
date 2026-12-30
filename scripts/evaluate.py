"""Dense-matrix evaluation script for MariHA continual learning runs.

For every per-task checkpoint discovered under
``experiments/checkpoints/{run_label}/{run_prefix}_task{k}/`` and for every
unique scene in the subject's curriculum, this script runs ``n_episodes``
of the greedy policy and writes the result into a 2D matrix:

    returns_matrix[run_index][scene_id] = mean return

Behavioral stats (clear rate, x-distance, score, deaths) are aggregated
in a parallel ``behavioral_matrix``, and every attempt is a row of a table
written next to the JSON (``eval_results_attempts.tsv``). Per-scene and per-run metadata are
emitted alongside so downstream notebooks can derive whatever metric
they need (AP / BWT / forgetting / first-exposure-vs-final / etc.).

Usage::

    mariha-evaluate --subject sub-01 --agent sac --cl_method ewc \\
        --run_prefix 20260322_120000_seed0 --n_episodes 5

The ``--cl_method`` flag is optional; omit it to evaluate a vanilla
agent run.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import mariha.rl  # noqa: F401 — registers all built-in agents
from mariha.benchmark.config import _default_experiment_dir
from mariha.benchmark.registry import get_agent_class
from mariha.curriculum.loader import _SCENES_ROOT
from mariha.curriculum.sequences import HumanSequence
from mariha.env.base import SCENARIOS_DIR
from mariha.env.scenario_gen import load_metadata
from mariha.eval.limits import human_attempts, limits_by_scene, scene_limits, with_limits
from mariha.eval.metrics import attempt_rows, build_run_metadata, build_scene_metadata
from mariha.eval.runner import eval_on_scene, find_task_checkpoints
from mariha.eval.spawns import SPAWNS, spawns_by_scene
from mariha.utils.logging import EpochLogger

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def build_eval_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Dense per-(checkpoint, scene) evaluation of a MariHA agent."
    )
    p.add_argument("--subject", required=True, help="Subject ID, e.g. sub-01.")
    p.add_argument("--agent", default="sac", help="Agent name (from registry).")
    p.add_argument(
        "--cl_method",
        default=None,
        help="Continual learning method composed during training "
        "(must match mariha-run-cl). Omit for vanilla runs.",
    )
    p.add_argument(
        "--run_prefix",
        required=True,
        help="Run prefix, e.g. '20260322_120000_seed0'.",
    )
    p.add_argument(
        "--experiment_dir",
        default=_default_experiment_dir(),
        help="Root experiments directory "
             "(default: $MARIHA_DATA_ROOT/experiments if set, else 'experiments').",
    )
    p.add_argument(
        "--n_episodes",
        type=int,
        default=5,
        help="Episodes per (checkpoint, scene) cell (default: 5).",
    )
    p.add_argument(
        "--max_scenes",
        type=int,
        default=None,
        help="Evaluate only the first N scenes (debug).",
    )
    p.add_argument(
        "--max_checkpoints",
        type=int,
        default=None,
        help="Evaluate only the first N checkpoints, ordered by run_index (debug).",
    )
    p.add_argument(
        "--spawns",
        choices=SPAWNS,
        default="first",
        help="Start of the attempts at a scene: all from the human's first clip there "
             "(first, default), or each from its own clip, spaced evenly over the "
             "human's clips of that scene (spread).",
    )
    p.add_argument(
        "--limit",
        choices=("human", "scene"),
        default="human",
        help="Longest attempt allowed: the time the human took on that clip "
             "(human, default), or one limit per scene, computed from the attempts "
             "the same subject completed (scene).",
    )
    p.add_argument(
        "--limit_quantile",
        type=float,
        default=0.95,
        help="With --limit scene: quantile of the durations of the completed "
             "attempts (default: 0.95).",
    )
    p.add_argument(
        "--limit_multiplier",
        type=float,
        default=3.0,
        help="With --limit scene: the limit is this many times the quantile "
             "(default: 3).",
    )
    p.add_argument(
        "--record_dir",
        default=None,
        help="Record every scored attempt as one .bk2, in "
             "{record_dir}/task-{run_index}/try-{attempt}/, each laid out like "
             "mario.scenes. The recordings embed the start state of the human clip: "
             "keep them where that dataset may live. Nothing is recorded by default.",
    )
    p.add_argument(
        "--end_on_death",
        action="store_true",
        help="End an attempt at the first sign of a death (Mario is hit, or falls below "
             "the screen), and never count it as cleared. By default it goes on until "
             "the counter of lives drops, three or four seconds later.",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden_sizes", nargs="*", type=int, default=[])
    p.add_argument("--activation", default="tanh")
    p.add_argument("--use_layer_norm", action="store_true")
    p.add_argument("--num_heads", type=int, default=1)
    p.add_argument("--hide_task_id", action="store_true")
    p.add_argument("--render_mode", default=None)
    p.add_argument(
        "--output",
        default=None,
        help="Output JSON path (default: auto-derived from experiment_dir/run_prefix).",
    )
    return p


def _build_eval_agent(agent_name: str, checkpoint_dir: Path, env, run_ids, args):
    """Instantiate an agent from the registry and load a checkpoint."""
    agent_cls = get_agent_class(agent_name)
    eval_logger = EpochLogger(
        output_dir="/tmp/mariha_eval_tmp",
        logger_output=["stdout"],
    )
    agent = agent_cls.from_args(args, env=env, logger=eval_logger, run_ids=run_ids)
    agent.load_checkpoint(checkpoint_dir)
    return agent


def _aggregate_behavioral(stats_list: list[dict]) -> dict:
    if not stats_list:
        return {}
    return {
        "clear_rate": float(np.mean([s.get("cleared", False) for s in stats_list])),
        "mean_x_traveled": float(np.mean([s.get("x_traveled", 0) for s in stats_list])),
        "mean_score_gained": float(np.mean([s.get("score_gained", 0) for s in stats_list])),
        "death_rate": float(np.mean([s.get("lives_lost", 0) for s in stats_list])),
    }


def main() -> None:
    parser = build_eval_parser()
    args = parser.parse_args()

    experiment_dir = Path(args.experiment_dir)
    agent_name = args.agent
    cl_name = args.cl_method
    run_label = f"{agent_name}_{cl_name}" if cl_name else agent_name
    # Checkpoints are namespaced by subject (see standard_checkpoint_dir).
    checkpoint_base = experiment_dir / "checkpoints" / run_label / args.subject

    task_checkpoints = find_task_checkpoints(checkpoint_base, args.run_prefix)
    if not task_checkpoints:
        logger.error(
            "No checkpoints found in %s matching prefix '%s'.",
            checkpoint_base, args.run_prefix,
        )
        sys.exit(1)

    sequence = HumanSequence(subject_id=args.subject)
    run_ids = sequence.run_ids
    scene_metadata = build_scene_metadata(sequence)
    run_metadata = build_run_metadata(sequence)

    # One spec per attempt. The task told to the agent is the run where the scene first
    # appears, whatever the clip: only the start state changes with ``--spawns``.
    eval_specs = spawns_by_scene(sequence, args.n_episodes, args.spawns)
    first_run = {}
    for spec in sequence:
        first_run.setdefault(spec.scene_id, spec.run_id)

    # The specs actually played; ``eval_specs`` keeps the human's own times.
    play_specs = eval_specs
    if args.limit == "scene":
        limits = limits_by_scene(scene_limits(
            human_attempts(_SCENES_ROOT, args.subject),
            args.limit_quantile, args.limit_multiplier,
        ))
        play_specs = {scene: with_limits(specs, limits) for scene, specs in eval_specs.items()}

    scene_meta_emu = load_metadata(SCENARIOS_DIR)
    scenes_to_eval = sorted(eval_specs.keys())
    if args.max_scenes is not None:
        scenes_to_eval = scenes_to_eval[: args.max_scenes]

    checkpoint_indexes = sorted(task_checkpoints.keys())
    if args.max_checkpoints is not None:
        checkpoint_indexes = checkpoint_indexes[: args.max_checkpoints]

    logger.info(
        "Dense eval: %d checkpoints x %d scenes x %d episodes",
        len(checkpoint_indexes), len(scenes_to_eval), args.n_episodes,
    )

    from mariha.env.continual import make_scene_env

    first_scene = scenes_to_eval[0]
    dummy_env = make_scene_env(
        scene_id=first_scene,
        exit_point=scene_meta_emu[first_scene]["exit_point"],
        run_id=run_ids[0],
        run_ids=run_ids,
    )
    # stable-retro allows one emulator per process, and ``eval_on_scene`` opens
    # its own. Agents only read the observation and action spaces of this env,
    # which outlive its emulator.
    dummy_env.close()

    returns_matrix: dict[str, dict[str, float]] = {}
    behavioral_matrix: dict[str, dict[str, dict]] = {}
    attempts: list[dict] = []

    for ci, run_index in enumerate(checkpoint_indexes):
        ckpt_path = task_checkpoints[run_index]
        logger.info(
            "[%d/%d] checkpoint run_index=%d (%s)",
            ci + 1, len(checkpoint_indexes), run_index, ckpt_path,
        )
        agent = _build_eval_agent(
            agent_name, ckpt_path, dummy_env, run_ids, args,
        )

        row_returns: dict[str, float] = {}
        row_behavioral: dict[str, dict] = {}
        for si, scene_id in enumerate(scenes_to_eval):
            specs = play_specs[scene_id]
            mean_ret, stats = eval_on_scene(
                agent, scene_id, specs, run_ids,
                n_episodes=args.n_episodes,
                run_id=first_run[scene_id],
                scenarios_dir=SCENARIOS_DIR,
                record_dir=(
                    Path(args.record_dir) / f"task-{run_index}" if args.record_dir else None
                ),
                end_on_death=args.end_on_death,
            )
            row_returns[scene_id] = float(mean_ret)
            rows = attempt_rows(
                run_index, specs, [s.max_steps for s in eval_specs[scene_id]], stats
            )
            attempts.extend(rows)
            row_behavioral[scene_id] = _aggregate_behavioral(stats)
            if rows:
                row_behavioral[scene_id]["clear_rate_within_human_time"] = float(
                    np.mean([row["within_human_time"] for row in rows])
                )
            logger.info(
                "    [%3d/%3d] %s  return=%.2f  clear=%.0f%%",
                si + 1, len(scenes_to_eval), scene_id,
                mean_ret,
                row_behavioral[scene_id].get("clear_rate", 0) * 100,
            )

        returns_matrix[str(run_index)] = row_returns
        behavioral_matrix[str(run_index)] = row_behavioral

    results = {
        "metadata": {
            "subject": args.subject,
            "agent": agent_name,
            "cl_method": cl_name,
            "run_label": run_label,
            "run_prefix": args.run_prefix,
            "n_episodes": args.n_episodes,
            "spawns": args.spawns,
            "end_on_death": args.end_on_death,
            "limit": args.limit,
            "limit_quantile": args.limit_quantile if args.limit == "scene" else None,
            "limit_multiplier": args.limit_multiplier if args.limit == "scene" else None,
            "n_scenes_evaluated": len(scenes_to_eval),
            "n_checkpoints_evaluated": len(checkpoint_indexes),
            "n_runs_in_curriculum": len(run_ids),
        },
        "returns_matrix": returns_matrix,
        "behavioral_matrix": behavioral_matrix,
        "scene_metadata": scene_metadata,
        "run_metadata": {str(k): v for k, v in run_metadata.items()},
    }

    if args.output:
        out_path = Path(args.output)
    else:
        run_dir = experiment_dir / args.subject / run_label / args.run_prefix
        run_dir.mkdir(parents=True, exist_ok=True)
        out_path = run_dir / "eval_results.json"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)

    attempts_path = out_path.with_name(f"{out_path.stem}_attempts.tsv")
    pd.DataFrame(attempts).to_csv(attempts_path, sep="\t", index=False)

    logger.info("Results saved to %s and %s", out_path, attempts_path)


if __name__ == "__main__":
    main()
