"""When an episode ends on a death, on made-up game variables. No emulator is opened."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import mariha.env.scene as scene
from mariha.env.scene import SceneEnv, death_sign

ALIVE = {"x_pos": 50, "lives": 2, "player_state": 8, "player_y_screen": 1}
HIT = {**ALIVE, "player_state": 11}
FALLING = {**ALIVE, "x_pos": 120, "player_y_screen": 2}
LOST = {**ALIVE, "lives": 1}


class FakeMario:
    """Returns one made-up ``info`` after another."""

    observation_space = action_space = None

    def __init__(self, **kwargs):
        self.infos = iter(())

    def reset(self, state_file, seed=None):
        return None, dict(ALIVE)

    def step(self, action):
        return None, 0.0, False, False, next(self.infos)


def _play(monkeypatch, infos, **options):
    """Play until the end. Returns (steps, terminated, last info, stats)."""
    monkeypatch.setattr(scene, "MarioEnv", FakeMario)
    env = SceneEnv("w1l1s0", exit_point=100, **options)
    env.reset(SimpleNamespace(max_steps=10, state_file="x.state"))
    env._base.infos = iter(infos)
    done = False
    while not done:
        _, _, terminated, truncated, info = env.step(None)
        done = terminated or truncated
    return info["step_count"], terminated, info, env.episode_stats


def test_sign_of_a_death():
    assert death_sign(ALIVE) is None
    assert death_sign({**ALIVE, "player_y_screen": 0}) is None  # above the screen
    assert death_sign(HIT) == "enemy"
    assert death_sign(FALLING) == "pit"


def test_default_waits_for_the_counter_of_lives(monkeypatch):
    steps, terminated, info, stats = _play(monkeypatch, [ALIVE, HIT, HIT, LOST])
    assert (steps, terminated, stats.lives_lost, stats.cleared) == (4, True, 1, False)
    assert "death_kind" not in info


def test_default_lets_a_falling_mario_succeed(monkeypatch):
    steps, _, _, stats = _play(monkeypatch, [ALIVE, FALLING])
    assert (steps, stats.cleared) == (2, True)


@pytest.mark.parametrize("end, kind", [(HIT, "enemy"), (FALLING, "pit")])
def test_option_ends_at_the_first_sign(monkeypatch, end, kind):
    steps, terminated, info, stats = _play(
        monkeypatch, [ALIVE, end, end, LOST], end_on_death=True)
    assert (steps, terminated) == (2, True)
    assert (stats.cleared, stats.outcome, stats.lives_lost) == (False, "failed", 1)
    assert info["death_kind"] == kind


def test_option_changes_nothing_without_a_death(monkeypatch):
    won = {**ALIVE, "x_pos": 100}
    steps, terminated, info, stats = _play(monkeypatch, [ALIVE, won], end_on_death=True)
    assert (steps, terminated, stats.cleared, stats.lives_lost) == (2, True, True, 0)
    assert info["death_kind"] is None
    steps, terminated, _, _ = _play(monkeypatch, [ALIVE] * 10, end_on_death=True)
    assert (steps, terminated) == (10, False)
