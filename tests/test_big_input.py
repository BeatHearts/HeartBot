"""Tests for the bigger input (encode_big, --big-input) and the remembered encodings."""

import numpy as np
import pyspiel

from src.envs.encoding import BIG_SIZE, ENCODING_SIZE, POINTS, encode, encode_big
from src.envs.hearts_env import HeartsEnv
from src.envs.selector_env import SelectorEnv
from src.evaluation import deal, play
from src.opponents.copy_bot import CopyBot
from src.opponents.random_bot import RandomBot
from src.ppo import make_ppo
from src.system_b import SPECIALISTS, SystemBBot

GAME = pyspiel.load_game("hearts")
# where the extra numbers sit after our 595
PLAYED_IN = slice(595, 647)
WON = slice(699, 907)
UNSEEN = slice(933, 985)
PASSED_LEFT = slice(985, 1037)
ON_TABLE = slice(370, 526)  # in our 595: the opponents' cards in the trick on the table


def test_big_input_adds_up():
    bots = [RandomBot(i) for i in range(4)]
    for seed in range(5):
        state = deal(GAME, seed)
        while not state.is_terminal():
            player = state.current_player()
            big = encode_big(state, player)
            assert big.shape == (BIG_SIZE,) and big.min() >= 0 and big.max() <= 1
            assert np.array_equal(big[:ENCODING_SIZE], encode(state, player))
            hand, played = big[:52], big[PLAYED_IN] > 0
            # every card is in exactly one place: our hand, played, passed by us, or unseen
            assert np.array_equal(hand + played + big[PASSED_LEFT] + big[UNSEEN], np.ones(52))
            won = big[WON].reshape(4, 52)
            assert won.sum() == played.sum() - big[ON_TABLE].sum()  # all cards of finished tricks
            assert (won @ POINTS).sum() <= 26
            state.apply_action(bots[player].pick(state))


def test_big_bots_play_and_load(tmp_path):
    make_ppo(HeartsEnv([None] * 3, big=True), seed=0, net_size=16).save(tmp_path / "big")
    bot = CopyBot(tmp_path / "big.zip")
    assert bot.encode is encode_big  # picked from the saved network's input size
    selector = make_ppo(SelectorEnv([None] * 3, [None] * 5, big=True), seed=0, net_size=16)
    b = SystemBBot(selector, [bot] * len(SPECIALISTS))
    assert b.encode is encode_big
    for seed in range(2):
        play(deal(GAME, seed), {0: b, 1: bot, 2: RandomBot(2), 3: RandomBot(3)})


def test_remembered_encodings_are_fresh_copies():
    bots = [RandomBot(i) for i in range(4)]
    state, other = deal(GAME, 3), deal(GAME, 4)
    for _ in range(30):
        player = state.current_player()
        first = encode_big(state, player)
        first[:] = 7  # a caller changing its copy must not change the remembered one
        assert np.array_equal(encode_big(state, player), encode_big(state.clone(), player))
        assert encode_big(state, player).max() <= 1
        # another state in between, then back: still this state's numbers (no stale observer)
        encode(other, other.current_player())
        assert np.array_equal(encode_big(state, player)[:ENCODING_SIZE], encode(state, player))
        state.apply_action(bots[player].pick(state))
