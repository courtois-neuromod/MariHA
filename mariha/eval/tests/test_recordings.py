"""Where the recordings of the scored attempts go. No emulator is opened."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from mariha.eval.runner import _keep_recording, recording_name


def _env():
    return SimpleNamespace(unwrapped=SimpleNamespace(stop_record=lambda: None))


def test_the_layout_of_mario_scenes():
    spec = SimpleNamespace(subject="sub-01", session="ses-001", run_number=2,
                           scene_id="w1l1s10", clip_code="00101010002331")
    assert recording_name(spec) == Path(
        "sub-01/ses-001/gamelogs/sub-01_ses-001_task-mario_run-02_level-w1l1"
        "_scene-10_clip-00101010002331.bk2")


def test_an_annexed_recording_is_replaced_and_its_content_kept(tmp_path):
    scratch, annexed = tmp_path / "scratch", tmp_path / "annexed"
    scratch.mkdir()
    (scratch / "movie.bk2").write_text("new")
    annexed.write_text("old")
    target = tmp_path / "out" / "clip.bk2"
    target.parent.mkdir()
    target.symlink_to(annexed)
    _keep_recording(_env(), scratch, target)
    assert target.read_text() == "new" and not target.is_symlink()
    assert annexed.read_text() == "old"
    with pytest.raises(RuntimeError, match="found 0"):
        _keep_recording(_env(), scratch, target)
