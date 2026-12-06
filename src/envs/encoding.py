"""Turns a Hearts state into the 595 numbers our networks see.

Everything is read from OpenSpiel's information-state tensor, which only holds
what the player is allowed to know. Seats are rotated so the player is always
"me": 0 = me, 1 = left, 2 = across, 3 = right.
"""

import numpy as np
import pyspiel
from open_spiel.python.observation import make_observation

ENCODING_SIZE = 595

HEARTS = 2  # suit of a card is card % 4
QUEEN_SPADES = 43

# Where things sit in OpenSpiel's 5,088 numbers (hearts.cc, InformationStateTensor)
PASS_DIR = slice(0, 4)  # no pass, left, across, right
PASSED = slice(56, 108)
RECEIVED = slice(108, 160)  # stays empty until everyone has passed
HAND = slice(160, 212)
TRICKS_START = 356  # then 13 tricks x 7 seat slots x 52 cards

# The observer is OpenSpiel's fast way to get the tensor
_game = pyspiel.load_game("hearts")
_observer = make_observation(_game, pyspiel.IIGObservationType(perfect_recall=True))


NO_PASS = 0  # a hand's first chance outcome is the pass direction; 0 means no passing
DEAL_DONE = 53  # moves in the history after the pass direction and the 52 dealt cards
PASS_DONE = DEAL_DONE + 12  # after all 4 players passed 3 cards each


def is_passing(state):
    """True while the players are still picking cards to pass."""
    history = state.history()
    return DEAL_DONE <= len(history) < PASS_DONE and history[0] != NO_PASS


def is_penalty(card):
    return card % 4 == HEARTS or card == QUEEN_SPADES


def penalty_index(card):
    # 13 hearts by rank, then the Q of spades last
    return 13 if card == QUEEN_SPADES else card // 4


def encode(state, player):
    """The 595 numbers for the player who is about to move."""
    if state.current_player() != player:
        raise ValueError("encode() is for the player about to move")
    _observer.set_from(state, player)
    info = _observer.tensor

    pass_dir = info[PASS_DIR]
    received = info[RECEIVED]
    passing = pass_dir[0] == 0 and received.sum() == 0

    earlier = np.zeros((4, 52))  # cards each player played in finished tricks
    current = np.zeros((3, 52))  # left, across, right in the trick on the table
    taken = np.zeros((4, 14))  # penalty cards each player has won
    missing = np.zeros((3, 4))  # suits left, across, right have run out of
    hearts_broken = 0

    tricks = info[TRICKS_START:].reshape(13, 7, 52)
    for trick in tricks:
        # A trick's cards sit in neighbouring slots starting at the leader's
        # seat (slots go N E S W N E S), so slot % 4 is who played the card.
        plays = [(slot % 4, np.flatnonzero(trick[slot])[0])
                 for slot in range(7) if trick[slot].any()]
        if not plays:
            break
        led_suit = plays[0][1] % 4

        for seat, card in plays:
            who = (seat - player) % 4
            if is_penalty(card):
                hearts_broken = 1
            if who != 0 and card % 4 != led_suit:
                missing[who - 1, led_suit] = 1

        if len(plays) == 4:
            followed = [p for p in plays if p[1] % 4 == led_suit]
            winner = (max(followed, key=lambda p: p[1] // 4)[0] - player) % 4
            for seat, card in plays:
                earlier[(seat - player) % 4, card] = 1
                if is_penalty(card):
                    taken[winner, penalty_index(card)] = 1
        else:
            for seat, card in plays:
                current[(seat - player) % 4 - 1, card] = 1

    phase = [1, 0] if passing else [0, 1]
    return np.concatenate([
        info[HAND], phase, pass_dir, info[PASSED], received,
        earlier.ravel(), current.ravel(), taken.ravel(),
        [hearts_broken], missing.ravel(),
    ]).astype(np.float32)
