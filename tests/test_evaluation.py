import pyspiel

from src.evaluation import deal, evaluate
from src.opponents.random_bot import RandomBot


class SpyBot(RandomBot):
    """A random bot that remembers which seats it played."""

    def __init__(self):
        super().__init__(seed=0)
        self.seats = set()

    def pick(self, state):
        self.seats.add(state.current_player())
        return super().pick(state)


def test_same_seed_same_deal():
    game = pyspiel.load_game("hearts")
    assert deal(game, 7).history() == deal(game, 7).history()
    assert deal(game, 7).history() != deal(game, 8).history()


def test_bot_plays_every_seat():
    spy = SpyBot()
    points = evaluate(spy, [RandomBot(i) for i in (1, 2, 3)], seeds=[0])
    assert spy.seats == {0, 1, 2, 3}
    assert points.shape == (1, 4)


def test_random_against_random():
    # all 4 players random: about 26 / 4 = 6.5 points per hand, a bit more with moons
    points = evaluate(RandomBot(0), [RandomBot(i) for i in (1, 2, 3)], seeds=range(200))
    assert ((0 <= points) & (points <= 26)).all()
    assert 5.5 < points.mean() < 7.5
