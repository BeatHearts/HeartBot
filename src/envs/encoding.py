"""Turns a Hearts state into the 595 numbers our networks see.

Everything is read from OpenSpiel's information-state tensor, which only holds
what the player is allowed to know. Seats are rotated so the player is always
"me": 0 = me, 1 = left, 2 = across, 3 = right.
"""

import functools

import numpy as np
import pyspiel
from open_spiel.python.observation import make_observation

from src.envs.scoring import TOTAL_POINTS

ENCODING_SIZE = 595
BIG_SIZE = ENCODING_SIZE + 445  # with big=True (--big-input), see encode

HEARTS = 2  # suit of a card is card % 4
QUEEN_SPADES = 43
POINTS = np.array([13 if card == QUEEN_SPADES else int(card % 4 == HEARTS) for card in range(52)])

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


def winner_of(plays):
    """Who wins (or is winning) a trick: the highest card of the suit led."""
    led_suit = plays[0][1] % 4
    return max((p for p in plays if p[1] % 4 == led_suit), key=lambda p: p[1] // 4)[0]


def remember_last(f):
    """Keep f's last answer: System B encodes each move twice (its selector, then the
    specialist it picked). The history fixes the whole state, so it is a safe key.
    Every caller gets its own copy."""
    last = {}

    @functools.wraps(f)
    def remembered(state, player):
        key = (player, tuple(state.history()))
        if key not in last:
            last.clear()
            last[key] = f(state, player)
        return last[key].copy()
    return remembered


def _encode(state, player, big=False):
    """The 595 numbers for the player who is about to move.

    big=True (--big-input): 445 more, 1,040 in total: when
    each card was played and who led each trick, every card each player has won and their
    points, the trick on the table (how far along, who is winning it, its points), the cards
    we haven't seen, our passed cards not played yet, and how many cards we have passed."""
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
    played_in = np.zeros(52)  # big: (trick number + 1) / 13 for each played card
    leader = np.zeros((13, 4))  # big: who led each trick
    won = np.zeros((4, 52))  # big: every card each player has won
    winning = np.zeros(4)  # big: who is winning the trick on the table

    tricks = info[TRICKS_START:].reshape(13, 7, 52)
    filled, cards = tricks.any(axis=2).tolist(), tricks.argmax(axis=2).tolist()  # all slots at once: fast
    for t in range(13):
        # A trick's cards sit in neighbouring slots starting at the leader's
        # seat (slots go N E S W N E S), so slot % 4 is who played the card.
        plays = [(slot % 4, cards[t][slot]) for slot in range(7) if filled[t][slot]]
        if not plays:
            break
        led_suit = plays[0][1] % 4
        leader[t, (plays[0][0] - player) % 4] = 1
        winner = (winner_of(plays) - player) % 4  # who won the trick (or is winning it)

        for seat, card in plays:
            who = (seat - player) % 4
            played_in[card] = (t + 1) / 13
            if is_penalty(card):
                hearts_broken = 1
            if who != 0 and card % 4 != led_suit:
                missing[who - 1, led_suit] = 1

        if len(plays) == 4:
            for seat, card in plays:
                earlier[(seat - player) % 4, card] = 1
                won[winner, card] = 1
                if is_penalty(card):
                    taken[winner, penalty_index(card)] = 1
        else:
            winning[winner] = 1
            for seat, card in plays:
                current[(seat - player) % 4 - 1, card] = 1

    phase = [1, 0] if passing else [0, 1]
    numbers = [
        info[HAND], phase, pass_dir, info[PASSED], received,
        earlier.ravel(), current.ravel(), taken.ravel(),
        [hearts_broken], missing.ravel(),
    ]
    if big:
        hand, passed, not_played = info[HAND], info[PASSED], played_in == 0
        trick_number, position, pass_step = np.zeros(13), np.zeros(4), np.zeros(3)
        if passing:
            pass_step[min(int(passed.sum()), 2)] = 1
        else:
            trick_number[int(earlier.sum()) // 4] = 1  # tricks finished so far
            position[int(current.sum())] = 1  # cards already on the table
        numbers += [
            played_in, leader.ravel(), won.ravel(), won @ POINTS / TOTAL_POINTS,
            trick_number, position, winning, [POINTS @ current.sum(axis=0) / TOTAL_POINTS],
            (1 - hand) * (1 - passed) * not_played, passed * not_played, pass_step,
        ]
    return np.concatenate(numbers).astype(np.float32)


def _encode_big(state, player):
    """The 1,040 numbers of --big-input (see encode)."""
    return _encode(state, player, big=True)


encode = remember_last(_encode)
encode_big = remember_last(_encode_big)


def encoder_for(size):
    """encode or encode_big, for a network whose input has `size` numbers (the selector: 5 more)."""
    return encode_big if size >= BIG_SIZE else encode
