"""Which clip each attempt starts from, on made-up clips. No emulator is opened."""

from __future__ import annotations

import pytest

from mariha.curriculum.episode import EpisodeSpec
from mariha.eval.metrics import attempt_rows
from mariha.eval.runner import eval_on_scene
from mariha.eval.spawns import spawns_by_scene


def _specs(scene: str, n: int) -> list[EpisodeSpec]:
    return [
        EpisodeSpec(
            state_file="x.state", max_steps=100 + i, scene_id=scene, clip_code=f"{i:014d}",
            subject="sub-xx", session="ses-001", run_number=1, run_id="ses-001_run-01",
            run_index=0, outcome="completed", phase="discovery", level="w1l1",
        )
        for i in range(n)
    ]


def _codes(specs) -> list[int]:
    return [int(spec.clip_code) for spec in specs]


def test_first_is_the_first_clip_every_time():
    assert _codes(spawns_by_scene(_specs("w1l1s0", 9), 3)["w1l1s0"]) == [0, 0, 0]


@pytest.mark.parametrize(
    "clips, expected",
    [(42, [4, 12, 21, 29, 37]), (5, [0, 1, 2, 3, 4]), (2, [0, 0, 1, 1, 1]), (1, [0] * 5)],
)
def test_spread_covers_the_clips_in_order(clips, expected):
    assert _codes(spawns_by_scene(_specs("w1l1s0", clips), 5, "spread")["w1l1s0"]) == expected


def test_scenes_are_kept_apart():
    chosen = spawns_by_scene(_specs("w1l1s0", 4) + _specs("w1l1s1", 2), 2, "spread")
    assert {scene: _codes(specs) for scene, specs in chosen.items()} == {
        "w1l1s0": [1, 3], "w1l1s1": [0, 1]}


def test_an_unknown_rule_is_refused():
    with pytest.raises(ValueError, match="unknown spawns"):
        spawns_by_scene(_specs("w1l1s0", 1), 1, "random")


def test_each_attempt_is_scored_against_its_own_clip():
    specs = _specs("w1l1s0", 2)
    stats = {"outcome": "completed", "lives_lost": 0, "steps": 101, "cleared": True}
    rows = attempt_rows(0, specs, [s.max_steps for s in specs], [stats, stats])
    assert [(r["clip_code"][-1], r["within_human_time"]) for r in rows] == [
        ("0", False), ("1", True)]


def test_as_many_specs_as_episodes():
    with pytest.raises(ValueError, match="2 episode specs for 3 episodes"):
        eval_on_scene(None, "w1l1s0", _specs("w1l1s0", 2), ["ses-001_run-01"], n_episodes=3)
