import pyspiel

from src.envs.encoding import encode, is_passing
from src.evaluation import deal, play
from src.opponents.random_bot import RandomBot
from src.opponents.two_phase_bot import TwoPhaseBot


class CheckingBot(RandomBot):
    """A random bot that checks is_passing against the passing flag in the 595 numbers."""

    def pick(self, state):
        flag = encode(state, state.current_player())[52]  # 1 while passing
        assert is_passing(state) == (flag == 1)
        return super().pick(state)


class CountingBot(RandomBot):
    """A random bot that counts its moves."""

    def __init__(self, seed):
        super().__init__(seed)
        self.moves = 0

    def pick(self, state):
        self.moves += 1
        return super().pick(state)


def test_is_passing_matches_encoding():
    game = pyspiel.load_game("hearts")
    bot = CheckingBot(0)
    for seed in range(50):
        play(deal(game, seed), {seat: bot for seat in range(4)})


def test_two_phase_bot_splits_moves():
    # one TwoPhaseBot in all 4 seats: the player makes all 52 card plays of every hand,
    # the passer makes the 12 passes (4 players x 3 cards) of the hands that have passing
    passer, player = CountingBot(1), CountingBot(2)
    bot = TwoPhaseBot(passer, player)
    game = pyspiel.load_game("hearts")
    for seed in range(20):
        play(deal(game, seed), {seat: bot for seat in range(4)})
    assert player.moves == 52 * 20
    assert passer.moves % 12 == 0 and 0 < passer.moves < 12 * 20
