"""Rewards for the bot being trained, given when the hand ends.

Each one is reward(state, seat) for a finished hand.
"""

from src.envs.scoring import TOTAL_POINTS, final_penalties, moon_shooter, raw_points


def normal_reward(state, seat):
    """Minus our points / 26: from 0 (best) to -1. For A and most of B."""
    return -final_penalties(state)[seat] / TOTAL_POINTS


def moon_reward(state, seat):
    """For the moon shooter and moon passer: points we took / 26, plus 1 if we took all 26."""
    penalties = final_penalties(state)
    bonus = 1 if moon_shooter(penalties) == seat else 0
    return raw_points(penalties)[seat] / TOTAL_POINTS + bonus
