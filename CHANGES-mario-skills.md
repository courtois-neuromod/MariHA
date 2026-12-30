# Changes of the branch `dev_mario_skills`

This branch develops, inside MariHA, the scoring rules of the **mario-skills** study
(`mario-skills.paper` and its handbook, `mario-skills.handbook`). It is long-lived and
meant to be merged into `main` in bulk; this file is the draft of the merge request.

Every change of behaviour is an **option whose default keeps what MariHA does today**.
There is one entry per change, added in the same commit as the change.

## Changes

### 1. `evaluate.py` no longer opens two emulators

- **What:** the env that `scripts/evaluate.py` builds to give the agents their
  observation and action spaces is closed before the first scene is played.
- **Why:** stable-retro allows one emulator per process. The env stayed open while
  `eval_on_scene` opened its own, so the script stopped at the first scene with
  `RuntimeError: Cannot create multiple emulator instances per process`
  (seen at `af6065b`, with stable-retro as locked in `uv.lock`).
- **Handbook decision:** none, this is a bug fix. It is the one change without an option.
- **Flags:** none.
- **Files:** `scripts/evaluate.py`.
- **Tested:** on three real scenes with the random agent, which crashed before and
  completes now, with the same results twice; and with untrained networks of SAC, PPO
  and DQN, saved as checkpoints, which load and play.

### 2. A time limit by scene

- **What:** an attempt can be cut at one limit per scene, `multiplier` times the
  `quantile` of the durations of the attempts that the same participant completed there.
- **Why:** with the time the participant took on that very clip, an agent that is a
  little slower counts as failing, and where the participant died early the agent only
  gets the time until that death.
- **Handbook decision:** 0022, points 3 and 7 (nothing is pooled over participants).
- **Flags:** `evaluate.py --limit {human,scene}` (default `human`, as before),
  `--limit_quantile` (0.95), `--limit_multiplier` (3). The `metadata` of
  `eval_results.json` gains `limit`, `limit_quantile` and `limit_multiplier`.
- **Files:** `mariha/eval/limits.py` (new), `mariha/eval/__init__.py`,
  `scripts/evaluate.py`, `docs/api/eval.rst`.
- **Tested:** `mariha/eval/tests/test_limits.py`, on made-up attempts; the limits of
  sub-01 equal, value for value, the table `pilot-03` of `mario-skills.baselines`; on
  three real scenes, default flags give the same returns and behavioural matrices as
  before the change.
- **Needs:** every events table of the participant (`sub-XX/ses-*/func`). It stops when
  one is missing, or when the participant never completed one of the scenes.

### 3. One row per attempt, with two scores

- **What:** `evaluate.py` writes a table with one row per attempt next to its JSON
  (`eval_results_attempts.tsv`, or `<name>_attempts.tsv` with `--output <name>.json`):
  checkpoint (`run_index`), scene, clip, attempt, outcome, lives lost, frames, the
  human's frames, the limit, `cleared` and `within_human_time`. The behavioural matrix
  gains `clear_rate_within_human_time`.
- **Why:** averages hide the attempts. The second score is the one that stays comparable
  when the limit changes: with `--limit human` the two scores are equal.
- **Handbook decision:** 0022, point 4.
- **Flags:** none: the table and the key are additions, and no existing key changes.
- **Files:** `mariha/eval/metrics.py`, `mariha/eval/__init__.py`, `scripts/evaluate.py`.
- **Tested:** `mariha/eval/tests/test_attempts.py`; on three real scenes, every key that
  was in the JSON keeps its value, the rates of the matrix equal those computed from the
  table, and the two scores are equal with `--limit human`.
- **Note:** read `clip_code` as text, or its leading zeros are lost.

### 4. The scored attempts can be recorded

- **What:** every scored attempt is saved as one `.bk2`, in
  `{record_dir}/task-{run_index}/try-{attempt}/`. Each of these folders is laid out like
  `mario.scenes`, with the file names of `scripts/generate_model_bk2.py`.
- **Why:** the videos come from the attempts that are scored, never from separate ones.
- **Handbook decision:** 0022, point 5, and 0020 for the layout.
- **Flags:** `evaluate.py --record_dir` (default: nothing is recorded), and `record_dir`
  in `eval_on_scene`.
- **Files:** `mariha/eval/runner.py`, `mariha/eval/__init__.py`, `scripts/evaluate.py`.
- **Tested:** `mariha/eval/tests/test_recordings.py`; on twelve real scenes, two
  checkpoints and three attempts, every recording replays to the logged number of
  frames and the logged end, and the scores are the same with and without recording.
- **Note:** a recording embeds the start state of the human clip, which is restricted
  data. An existing recording is replaced.

### 5. The evaluation page says what the code does

- **What:** `docs/evaluation.rst` is rewritten for the changes above. It no longer
  describes `--eval_diagonal`, a final-checkpoint-only mode, AP, BWT, forgetting and
  plasticity, none of which exist in the code. Its section on
  `scripts/generate_model_bk2.py` is left as it was (see pull request #18).
- **Why:** the documented command stopped on an unknown option.
- **Handbook decision:** none; the disagreements are listed in its page
  `background/mariha.md`.
- **Files:** `docs/evaluation.rst`, `docs/api/eval.rst`, `mariha/eval/__init__.py`
  (docstring).
- **Tested:** read against `scripts/evaluate.py`, and the page parses as reStructuredText.

### 6. Each attempt can start from its own clip

- **What:** the attempts at a scene can start from different clips of the participant,
  spaced evenly over the clips of that scene, in the order they were played. The clips
  are the same for every agent and every checkpoint; nothing is drawn at random.
- **Why:** all the attempts at a scene start from one saved state, the participant's
  first clip there, so a clear rate says how often the agent gets through from that one
  start. When that state is an easy one (Mario already in the air at full speed, past the
  first gap), every attempt is easy.
- **Handbook decision:** none yet. It would revise 0022, point 2.
- **Flags:** `evaluate.py --spawns {first,spread}` (default `first`, as before). The
  `metadata` of `eval_results.json` gains `spawns`. `eval_on_scene` accepts one episode
  spec, as before, or one per episode; `attempt_rows` now takes one spec and one human
  time per attempt.
- **Files:** `mariha/eval/spawns.py` (new), `mariha/eval/runner.py`,
  `mariha/eval/metrics.py`, `mariha/eval/__init__.py`, `scripts/evaluate.py`,
  `docs/evaluation.rst`, `docs/api/eval.rst`, `README.md`.
- **Tested:** `mariha/eval/tests/test_spawns.py`; on three real scenes with the random
  agent, default flags give the same table of attempts, byte for byte, and the same JSON
  but for the new key; with `--spawns spread --limit scene --record_dir`, the five
  attempts at each scene start from five clips, and each is recorded under its own clip.
- **Note:** only clips whose `.state` file is on the machine are used, so the clips chosen
  depend on the sessions that are there. A scene with fewer clips than attempts uses some
  of them again. The agent is told the task of the scene's first clip in both cases.

### 7. An attempt can end at the first sign of a death

- **What:** with the option on, an episode ends as soon as the game shows that Mario is
  dying (`player_state` is 11) or is below the screen (`player_y_screen` above 1), and
  it is never a success. The last `info` gains `death_kind`: `pit` when Mario is below
  the screen, `enemy` for any other death, `None` when he did not die.
- **Why:** the counter of lives drops 170 to 260 frames after the death. The agent plays
  on for nothing, a death close to the limit is taken for a timeout, and a Mario who
  falls past the exit counts as having cleared the scene.
- **Handbook decision:** 0028, proposed and not accepted yet.
- **Flags:** `evaluate.py --end_on_death` (off by default); `end_on_death` in `SceneEnv`,
  `make_scene_env` and `eval_on_scene`. The `metadata` of `eval_results.json` gains
  `end_on_death`.
- **Files:** `mariha/env/scene.py`, `mariha/env/continual.py`, `mariha/eval/runner.py`,
  `scripts/evaluate.py`, `docs/evaluation.rst`.
- **Tested:** `mariha/eval/tests/test_end_on_death.py`; on twelve real scenes with the
  random agent, default flags give the same table of attempts, byte for byte, and the
  same JSON but for the new key. The 354 recorded attempts of the models of
  `mario-skills.baselines` (`pilot-03` and `pilot-04`) replay with the logged end and
  number of frames when the option is off. When it is on, their 93 deaths all end
  earlier, and 49 attempts logged as cleared or out of time become deaths. Played on
  after the sign, all 49 lose a life.
- **Note:** a clip that starts with Mario already below the screen (`w1l3s6` and
  `w2l1s11`, first clip of sub-01) ends at its first step.

## Left for later

Each of these needs a decision in the study's handbook first.

- A colour observation option in `make_scene_env`.
- Scoring an agent that has no checkpoint.
- Two players that never look at the game, as registered agents. One needs the button
  presses of the participant, which MariHA does not read.

## Seen, not changed

- `mariha/rl/tests/test_sac_integration.py` fails at `af6065b` as well: its made-up
  logger does not accept the `display` argument of `store()`. All other tests pass.

- `--eval_diagonal`, AP, BWT or forgetting are still mentioned in `README.md`,
  `docs/getting_started.rst`, `docs/adding_an_agent.md`, `docs/architecture.rst`
  and the docstring of `mariha/rl/random/agent.py`.

- Open pull request #18 rewrites parts of `scripts/generate_model_bk2.py`. This branch
  does not touch that file.
