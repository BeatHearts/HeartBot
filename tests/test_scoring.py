"""Tests for src/envs/scoring.py."""

import random

import pyspiel
import pytest

from src.envs.scoring import final_penalties, moon_shooter, raw_points

HEARTS = 2  # suit of a card is card % 4; hearts is suit 2
QUEEN_SPADES = 43  # rank 10 (Q) * 4 + suit 3 (spades)


def play_random_hand(rng):
    """Play one hand with random legal moves and return the finished state."""
    state = pyspiel.load_game("hearts").new_initial_state()
    while not state.is_terminal():
        if state.is_chance_node():
            actions = [a for a, _ in state.chance_outcomes()]
            state.apply_action(rng.choice(actions))
        else:
            state.apply_action(rng.choice(state.legal_actions()))
    return state


def count_raw_points(state):
    """Count the hearts and Q of spades each player won, trick by trick."""
    history = state.full_history()
    pass_direction = history[0].action  # 0 means no passing this hand
    player_moves = [h for h in history if h.player >= 0]
    plays = player_moves[12:] if pass_direction != 0 else player_moves

    points = [0, 0, 0, 0]
    for i in range(0, 52, 4):
        trick = plays[i:i + 4]
        led_suit = trick[0].action % 4
        followers = [m for m in trick if m.action % 4 == led_suit]
        winner = max(followers, key=lambda m: m.action // 4).player
        for m in trick:
            if m.action % 4 == HEARTS:
                points[winner] += 1
            elif m.action == QUEEN_SPADES:
                points[winner] += 13
    return points


def test_examples():
    assert moon_shooter([5, 0, 13, 8]) is None
    assert raw_points([5, 0, 13, 8]) == [5, 0, 13, 8]
    assert moon_shooter([26, 0, 26, 26]) == 1
    assert raw_points([26, 0, 26, 26]) == [0, 26, 0, 0]


def test_random_hands():
    rng = random.Random(0)
    moons = 0
    for _ in range(500):
        state = play_random_hand(rng)
        penalties = final_penalties(state)
        raw = raw_points(penalties)
        assert sum(penalties) in (26, 78)
        assert sum(raw) == 26
        assert raw == count_raw_points(state)
        if moon_shooter(penalties) is not None:
            moons += 1
    assert moons > 0  # make sure the moon case was actually tested


def test_unfinished_hand_raises():
    state = pyspiel.load_game("hearts").new_initial_state()
    with pytest.raises(ValueError):
        final_penalties(state)
