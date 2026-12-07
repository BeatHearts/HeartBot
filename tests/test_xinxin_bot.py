import pyspiel
import pytest

from src.evaluation import deal, play
from src.opponents.random_bot import RandomBot
from src.opponents.xinxin_bot import XinxinBot

pytestmark = pytest.mark.skipif(not hasattr(pyspiel, "make_xinxin_bot"),
                                reason="needs the xinxin build: ../open_spiel_xinxin/venv/bin/python")


def test_xinxin_plays_full_hands():
    # the same bots across hands: each new hand restarts them
    game = pyspiel.load_game("hearts")
    bots = {0: XinxinBot(), 1: RandomBot(1), 2: XinxinBot(), 3: RandomBot(3)}
    for seed in range(5):
        assert sum(play(deal(game, seed), bots)) in (26, 78)  # a normal hand, or a moon
