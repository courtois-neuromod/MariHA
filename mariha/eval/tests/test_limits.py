"""The limits by scene, on made-up attempts."""

from __future__ import annotations

import pandas as pd
import pytest

from mariha.curriculum.episode import EpisodeSpec
from mariha.eval.limits import human_attempts, limits_by_scene, scene_limits, with_limits


def _spec(scene_id: str, max_steps: int = 100) -> EpisodeSpec:
    return EpisodeSpec(
        state_file="x.state", max_steps=max_steps, scene_id=scene_id,
        clip_code="00000000000001", subject="sub-xx", session="ses-001", run_number=1,
        run_id="ses-001_run-01", run_index=0, outcome="completed", phase="discovery",
        level="w1l1",
    )


def test_limits_ignore_deaths_and_resist_one_odd_attempt():
    attempts = pd.DataFrame({
        "scene_id": "a",
        "frames": [100] * 99 + [5000] + [9000],
        "outcome": ["completed"] * 100 + ["death"],
    })
    (row,) = scene_limits(attempts, 0.95, 2).to_dict("records")
    assert (row["limit_frames"], row["completed_attempts"], row["slowest_frames"]) == (
        200, 100, 5000)


def test_the_limit_is_rounded_up():
    attempts = pd.DataFrame({
        "scene_id": "a", "frames": [10, 11], "outcome": "completed"})
    assert limits_by_scene(scene_limits(attempts, 0.5, 1)) == {"a": 11}


def test_a_scene_never_completed_has_no_limit():
    attempts = pd.DataFrame({
        "scene_id": ["a", "b"], "frames": [10, 10], "outcome": ["completed", "death"]})
    with pytest.raises(ValueError, match="for: b"):
        scene_limits(attempts, 0.95, 2)


def test_human_attempts_stops_on_a_missing_table(tmp_path):
    folder = tmp_path / "sub-01" / "ses-001" / "func"
    folder.mkdir(parents=True)
    pd.DataFrame({
        "trial_type": ["gym-retro_game", "scene"], "scene_id": [None, "a"],
        "clip_code": [None, "001"], "outcome": [None, "completed"],
        "frame_start": [None, 100], "frame_stop": [None, 160],
    }).to_csv(folder / "x_run-01_desc-scenes_events.tsv", sep="\t", index=False)
    assert human_attempts(tmp_path, "sub-01").to_dict("records") == [
        {"scene_id": "a", "outcome": "completed", "frames": 60}]
    (folder / "x_run-02_desc-scenes_events.tsv").symlink_to(tmp_path / "absent")
    with pytest.raises(FileNotFoundError, match="1 events table"):
        human_attempts(tmp_path, "sub-01")
    with pytest.raises(FileNotFoundError, match="all events table"):
        human_attempts(tmp_path, "sub-02")


def test_with_limits_leaves_the_originals_alone():
    specs = [_spec("a"), _spec("b")]
    assert [s.max_steps for s in with_limits(specs, {"a": 300, "b": 50})] == [300, 50]
    assert [s.max_steps for s in specs] == [100, 100]
    with pytest.raises(KeyError, match="scene b"):
        with_limits(specs, {"a": 300})
