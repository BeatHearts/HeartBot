import pyspiel

from src.evaluation import deal, play
from src.opponents.ismcts_bot import ismcts_bot
from src.opponents.random_bot import RandomBot


def test_ismcts_bot_plays_full_hands():
    # in hands with passing, the Cautious bot passes for it
    game = pyspiel.load_game("hearts")
    bot = ismcts_bot(seed=0)
    for seed in range(3):
        penalties = play(deal(game, seed), {0: bot, 1: RandomBot(1), 2: RandomBot(2), 3: RandomBot(3)})
        assert sum(penalties) in (26, 78)  # a normal hand, or a moon (0 + 26 + 26 + 26)
