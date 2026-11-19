"""Tests for src/envs/encoding.py.

We rebuild every block from the move history, which is a different source
than OpenSpiel's tensor, and check it matches encode().
"""

import random

import numpy as np
import pyspiel

from src.envs.encoding import ENCODING_SIZE, encode

HEARTS = 2
QUEEN_SPADES = 43
RECEIVED = slice(110, 162)  # after hand (52), phase (2), pass dir (4), passed (52)


def is_penalty(card):
    return card % 4 == HEARTS or card == QUEEN_SPADES


def card_vector(cards):
    v = np.zeros(52)
    v[list(cards)] = 1
    return v


def expected_encoding(state, player):
    history = state.full_history()
    pass_dir = history[0].action
    deal = [h.action for h in history[1:53]]  # card k goes to seat k % 4
    moves = history[53:]  # no more chance steps after the deal

    passing = pass_dir != 0 and len(moves) < 12
    passes = moves[:12] if pass_dir != 0 else []
    plays = moves[12:] if pass_dir != 0 else moves

    my_passed = [m.action for m in passes if m.player == player]
    received = []
    if pass_dir != 0 and not passing:
        passer = (player - pass_dir) % 4
        received = [m.action for m in passes if m.player == passer]

    # A picked card leaves the hand right away; received cards (empty while
    # passing) only arrive once everyone has passed
    hand = {c for k, c in enumerate(deal) if k % 4 == player}
    hand = (hand - set(my_passed)) | set(received)
    hand -= {m.action for m in plays if m.player == player}

    earlier = np.zeros((4, 52))
    current = np.zeros((3, 52))
    taken = np.zeros((4, 14))
    missing = np.zeros((3, 4))
    hearts_broken = 0
    for i in range(0, len(plays), 4):
        trick = plays[i:i + 4]
        led_suit = trick[0].action % 4
        for m in trick:
            who = (m.player - player) % 4
            if is_penalty(m.action):
                hearts_broken = 1
            if who != 0 and m.action % 4 != led_suit:
                missing[who - 1, led_suit] = 1
        if len(trick) == 4:
            followed = [m for m in trick if m.action % 4 == led_suit]
            winner = (max(followed, key=lambda m: m.action // 4).player - player) % 4
            for m in trick:
                earlier[(m.player - player) % 4, m.action] = 1
                if m.action == QUEEN_SPADES:
                    taken[winner, 13] = 1
                elif m.action % 4 == HEARTS:
                    taken[winner, m.action // 4] = 1
        else:
            for m in trick:
                current[(m.player - player) % 4 - 1, m.action] = 1

    return np.concatenate([
        card_vector(hand), [1, 0] if passing else [0, 1], np.eye(4)[pass_dir],
        card_vector(my_passed), card_vector(received),
        earlier.ravel(), current.ravel(), taken.ravel(),
        [hearts_broken], missing.ravel(),
    ])


def random_decisions(num_hands, seed):
    """Every (state, player) where someone has to move, in random hands."""
    rng = random.Random(seed)
    game = pyspiel.load_game("hearts")
    for _ in range(num_hands):
        state = game.new_initial_state()
        while not state.is_terminal():
            if state.is_chance_node():
                state.apply_action(rng.choice([a for a, _ in state.chance_outcomes()]))
            else:
                yield state, state.current_player()
                state.apply_action(rng.choice(state.legal_actions()))


def test_matches_history():
    for state, player in random_decisions(200, seed=0):
        x = encode(state, player)
        assert x.shape == (ENCODING_SIZE,)
        np.testing.assert_array_equal(x, expected_encoding(state, player))


def test_received_hidden_while_passing():
    checked = 0
    for state, player in random_decisions(50, seed=1):
        x = encode(state, player)
        if x[52] == 1:  # phase says passing
            assert x[RECEIVED].sum() == 0
            checked += 1
    assert checked > 0
