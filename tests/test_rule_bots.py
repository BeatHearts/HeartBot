import numpy as np
import pyspiel

from src.envs.encoding import encode
from src.envs.scoring import raw_points
from src.evaluation import deal, play
from src.opponents.random_bot import RandomBot
from src.opponents.rule_bots import RULE_BOTS, CautiousBot, LowBot, ShooterBot, add_rule_bot, current_trick
from src.opponents.test_rule_bots import OpportunistBot

CURRENT = slice(370, 526)  # where the cards on the table sit in the 595 numbers
game = pyspiel.load_game("hearts")


class Checked:
    """Wraps a bot: checks that its card is legal and that current_trick matches the encoding."""

    def __init__(self, bot):
        self.bot = bot

    def pick(self, state):
        assert len(current_trick(state)) == encode(state, state.current_player())[CURRENT].sum()
        card = self.bot.pick(state)
        assert card in state.legal_actions()
        return card


def points(bots, hands):
    """Each seat's points (taken, before the moon rule) in the given number of hands."""
    return np.array([raw_points(play(deal(game, seed), dict(enumerate(bots)))) for seed in range(hands)])


def test_bots_play_legal_cards():
    for bot in (LowBot(), CautiousBot(), ShooterBot()):
        for seed in range(20):
            play(deal(game, seed), {seat: Checked(bot) for seat in range(4)})


def test_shooter_goes_for_the_moon():
    # against 3 cautious bots (measured: 20 of 26 points per hand, a moon in 30% of hands)
    taken = points([ShooterBot(), CautiousBot(), CautiousBot(), CautiousBot()], hands=100)
    assert taken[:, 0].mean() > 15
    assert (taken[:, 0] == 26).sum() >= 10


def test_add_rule_bot():
    rng = np.random.default_rng(0)
    for _ in range(20):
        bots = add_rule_bot(["copy", "copy", "copy"], rng)
        assert len(bots) == 3 and sum(bot in RULE_BOTS for bot in bots) == 1


def test_cautious_beats_random():
    # measured over 200 hands: it takes 1.4 points per hand
    taken = points([CautiousBot(), RandomBot(1), RandomBot(2), RandomBot(3)], hands=100)
    assert taken[:, 0].mean() < 4


def test_opportunist():
    for seed in range(20):  # one bot per seat: it remembers its choice during the hand
        play(deal(game, seed), {seat: Checked(OpportunistBot()) for seat in range(4)})
    # against 3 cautious bots it sometimes takes the moon (measured: in 7.6% of 1000 hands)
    taken = points([OpportunistBot(), CautiousBot(), CautiousBot(), CautiousBot()], hands=200)
    assert (taken[:, 0] == 26).sum() >= 5
