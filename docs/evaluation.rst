Evaluation
==========

``mariha-evaluate`` plays the checkpoints of a training run on the scenes of
the subject's curriculum, with learning frozen, and saves how each attempt
went.

Protocol
--------

Evaluation uses the **same scenes as training**.  For each unique scene in
the subject's curriculum, an attempt starts from the ``.state`` file of one of
the subject's clips, chosen by ``--spawns``:

``first`` (default)
    The first clip of the scene, for every attempt.  The attempts then differ
    only by what the agent does: a deterministic agent in a deterministic game
    repeats the same attempt.

``spread``
    One clip per attempt, spaced evenly over the subject's clips of the scene,
    in the order they were played.  The clips are the same for every agent and
    every checkpoint.  A scene with fewer clips than attempts uses each of
    them more than once.  See :mod:`mariha.eval.spawns`.

Only clips whose ``.state`` file is on the machine are used, with a warning for
the others: two machines that hold different sessions start from different
clips.  The agent is always told the task (run) of the first clip of the scene.

Every checkpoint found for the run (one per task, i.e. per BIDS run) plays
every scene ``n_episodes`` times with the greedy policy.  The cost is
therefore checkpoints × scenes × episodes: about 156,000 episodes for 100
checkpoints, 313 scenes and 5 episodes.  ``--max_checkpoints`` and
``--max_scenes`` keep only the first ones, for a quick check.

.. code-block:: bash

   mariha-evaluate \
     --subject     sub-01 \
     --agent       sac \
     --cl_method   ewc \
     --run_prefix  20260322_120000_seed0 \
     --n_episodes  5

The ``run_prefix`` is the timestamp + seed string from the training run
(printed to the console at training start and used to name log
directories).  Omit ``--cl_method`` for a run trained without one.

How long an attempt may last
----------------------------

An attempt ends when the scene is cleared, when Mario dies, or at the limit
set by ``--limit``:

``human`` (default)
    The time the human took on that very clip.  An agent that is a little
    slower than the human counts as failing, and where the human died early
    the agent gets only the time until that death.

``scene``
    One limit per scene: ``--limit_multiplier`` (default 3) times the
    ``--limit_quantile`` (default 0.95) of the durations of the attempts that
    the **same subject** completed at that scene.  It needs all the events
    tables of the subject (``sub-XX/ses-*/func``), and stops when one is
    missing or when the subject never completed one of the scenes.  See
    :mod:`mariha.eval.limits`.

Limits differ between subjects: compare clear rates within a subject.

By default a death ends the attempt when the counter of lives drops, three or
four seconds after Mario is hit or falls: he can still reach the exit, or the
limit, in between.  With ``--end_on_death`` the attempt ends at the first sign
of the death and is not cleared.  See :func:`mariha.env.scene.death_sign`.

Output
------

Results are saved to
``experiments/{subject}/{run_label}/{run_prefix}/eval_results.json``, where
``run_label`` is ``{agent}_{cl_method}``, or ``{agent}`` without a CL method
(``--output`` overrides the path):

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Key
     - Content
   * - ``metadata``
     - The settings: subject, agent, CL method, run, episodes, spawns, limit,
       ``end_on_death``, and how many scenes, checkpoints and runs there are.
   * - ``returns_matrix``
     - ``[run_index][scene_id]``: mean return over the attempts.
   * - ``behavioral_matrix``
     - ``[run_index][scene_id]``: the behavioral metrics below.
   * - ``scene_metadata``
     - Per scene: the run of its first exposure, its level, its number of clips.
   * - ``run_metadata``
     - Per run: its id, session, phase, levels, and numbers of scenes and clips.

``run_index`` is the position of a run in the curriculum, and names the
checkpoint saved after training on it.

Next to it, ``eval_results_attempts.tsv`` has **one row per attempt**:
``run_index``, ``scene_id``, ``clip_code``, ``attempt``, ``outcome``,
``lives_lost``, ``frames``, ``human_frames`` (the time the human took on that
clip), ``frame_limit``, and the two scores, ``cleared`` (within the limit) and
``within_human_time``.  Read ``clip_code`` as text, or its leading zeros are
lost.

Behavioral metrics
------------------

Derived from :class:`~mariha.env.scene.EpisodeStats` (collected during
eval rollouts):

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Metric
     - Description
   * - **clear_rate**
     - Fraction of attempts where Mario reached the scene exit point within
       the limit.
   * - **clear_rate_within_human_time**
     - Fraction of attempts where he did so within the time the human took on
       that clip.  Equal to ``clear_rate`` with ``--limit human``, and the one
       to compare between evaluations made with different limits.
   * - **mean_x_traveled**
     - Mean net X-distance covered per attempt.  Partial credit
       for how far the agent progressed even without completing the scene.
   * - **mean_score_gained**
     - Mean game score delta per attempt.
   * - **death_rate**
     - Fraction of attempts ending in Mario's death (lives lost).

Continual-learning metrics
--------------------------

Average performance, backward transfer, forgetting and plasticity are **not
computed**.  A task is a BIDS run and scenes recur across runs, so the
return on a scene reflects all of its earlier exposures and these metrics
partly lose their usual meaning.  The full matrix is saved instead, with the
metadata needed to derive whichever metric an analysis calls for
(see :mod:`mariha.eval.metrics`).

Recording the scored attempts
-----------------------------

With ``--record_dir DIR``, every scored attempt is saved as one ``.bk2``:

.. code-block:: text

   DIR/task-{run_index}/try-{attempt}/sub-01/ses-001/gamelogs/
     sub-01_ses-001_task-mario_run-01_level-w1l1_scene-0_clip-XXXXXXXXXXXXXX.bk2

Each ``try-`` folder is laid out like ``mario.scenes``.  An existing recording
is replaced.  The recordings embed the start state of the human clip: keep
them where that dataset may live.

Generating model BK2 replays
-----------------------------

``scripts/generate_model_bk2.py`` produces one BK2 replay file per clip in a
given BIDS run, using the checkpoint saved right after the model trained on
that run (``task_idx == run_index``).  This enables direct run-level
human/model comparison: every human BK2 in the run has a corresponding model
BK2 starting from the same ``.state`` file.

.. code-block:: bash

   python scripts/generate_model_bk2.py \
     --subject     sub-01 \
     --agent       dqn \
     --run_prefix  2026_05_04__13_15_00_seed0 \
     --run_id      ses-001_run-02

Output files are saved to
``experiments/{subject}/{run_label}/{run_prefix}/model_bk2/{run_id}/``,
named following the human BK2 convention with a ``_model-{run_label}``
suffix:

.. code-block:: text

   sub-01_ses-001_task-mario_level-w1l1_scene-0_clip-XXXXXXXX_model-dqn.bk2

Pass ``--output /path/to/dir`` to override the default output location.
