"""Tests for src/envs/hearts_env.py."""

import numpy as np
import pytest

from src.envs.hearts_env import HeartsEnv
from src.envs.scoring import final_penalties
from src.opponents.random_bot import RandomBot


def make_env():
    return HeartsEnv([RandomBot(seed) for seed in range(3)])


def play_hand(env, seed, rng):
    """Play one hand with random legal cards. Returns our number of moves and the reward."""
    obs, _ = env.reset(seed=seed)
    moves = 0
    while True:
        assert env.state.current_player() == env.me  # the env only stops on our turn
        assert obs.shape == (595,) and obs.dtype == np.float32
        legal = np.flatnonzero(env.action_masks())
        obs, reward, terminated, truncated, _ = env.step(rng.choice(legal))
        moves += 1
        assert not truncated
        if terminated:
            return moves, reward
        assert reward == 0  # no reward until the hand ends


def test_full_hands():
    env = make_env()
    rng = np.random.default_rng(0)
    seats = set()
    for seed in range(300):
        moves, reward = play_hand(env, seed, rng)
        passing = env.state.full_history()[0].action != 0
        assert moves == 13 + (3 if passing else 0)  # 3 passes (if any) + 13 cards
        assert reward == -final_penalties(env.state)[env.me] / 26
        seats.add(env.me)
    assert seats == {0, 1, 2, 3}


def test_same_seed_same_hand():
    a, b = make_env(), make_env()
    obs_a, _ = a.reset(seed=7)
    obs_b, _ = b.reset(seed=7)
    assert a.me == b.me
    np.testing.assert_array_equal(obs_a, obs_b)


def test_illegal_card_raises():
    env = make_env()
    env.reset(seed=0)
    illegal = np.flatnonzero(~env.action_masks())[0]
    with pytest.raises(ValueError):
        env.step(illegal)
