"""The table with one row per attempt, on made-up statistics."""

from __future__ import annotations

from mariha.curriculum.episode import EpisodeSpec
from mariha.env.scene import EpisodeStats
from mariha.eval.metrics import attempt_rows


def test_two_scores_from_one_attempt():
    spec = EpisodeSpec(
        state_file="x.state", max_steps=300, scene_id="w1l1s0",
        clip_code="00101010000122", subject="sub-xx", session="ses-001", run_number=1,
        run_id="ses-001_run-01", run_index=0, outcome="completed", phase="discovery",
        level="w1l1",
    )
    stats = [
        EpisodeStats("w1l1s0", cleared=True, steps=100, outcome="completed"),
        EpisodeStats("w1l1s0", cleared=True, steps=101, outcome="completed"),
        EpisodeStats("w1l1s0", steps=50, lives_lost=1),
    ]
    rows = attempt_rows(4, [spec] * 3, [100] * 3, [s.to_dict() for s in stats])
    assert [r["cleared"] for r in rows] == [True, True, False]
    assert [r["within_human_time"] for r in rows] == [True, False, False]
    assert [r["attempt"] for r in rows] == [0, 1, 2]
    assert {(r["run_index"], r["frame_limit"], r["human_frames"]) for r in rows} == {
        (4, 300, 100)}
