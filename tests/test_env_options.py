import numpy as np

from src.envs.hearts_env import HeartsEnv
from src.envs.rewards import moon_reward, normal_reward
from src.opponents.random_bot import RandomBot
from src.opponents.two_phase_bot import TwoPhaseBot

PASSING_FLAG = 52  # where the "passing" flag sits in the 595 numbers


def opponents():
    return [RandomBot(i) for i in (1, 2, 3)]


def passing_flags(env, hands):
    """Play hands with random moves. For each hand, the passing flag of each of our moves."""
    rng = np.random.default_rng(0)
    flags = []
    for seed in range(hands):
        obs, _ = env.reset(seed=seed)
        seen, done = [], False
        while not done:
            seen.append(obs[PASSING_FLAG])
            obs, _, done, _, _ = env.step(rng.choice(np.flatnonzero(env.action_masks())))
        flags.append(seen)
    return flags


def test_only_playing():
    # a random bot passes for us, so our bot makes the 13 card plays and no passes
    for seen in passing_flags(HeartsEnv(opponents(), helper=TwoPhaseBot(RandomBot(9), None)), hands=50):
        assert seen == [0] * 13


def test_only_passing():
    # a random bot plays for us, so our bot makes the 3 passes. Hands with no passing are skipped.
    for seen in passing_flags(HeartsEnv(opponents(), helper=TwoPhaseBot(None, RandomBot(9))), hands=50):
        assert seen == [1] * 3


def test_reward_option():
    env = HeartsEnv(opponents(), reward=moon_reward)
    rng = np.random.default_rng(0)
    for seed in range(20):
        env.reset(seed=seed)
        done = False
        while not done:
            _, reward, done, _, _ = env.step(rng.choice(np.flatnonzero(env.action_masks())))
        assert reward == moon_reward(env.state, env.me)


class FinishedHand:
    """A stand-in for a finished hand with the given final points."""

    def __init__(self, penalties):
        self.penalties = penalties

    def is_terminal(self):
        return True

    def returns(self):
        return [26 - p for p in self.penalties]


def test_rewards():
    hand = FinishedHand([25, 1, 0, 0])
    assert normal_reward(hand, 0) == -25 / 26
    assert moon_reward(hand, 0) == 25 / 26  # took 25 of 26: no bonus
    assert moon_reward(hand, 2) == 0

    moon = FinishedHand([0, 26, 26, 26])  # seat 0 took all 26
    assert normal_reward(moon, 0) == 0
    assert moon_reward(moon, 0) == 2  # 26 / 26 + the bonus
    assert moon_reward(moon, 1) == 0  # took nothing
