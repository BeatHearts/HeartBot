"""A rule bot for testing only: neither A nor B ever trains against it.

Opportunist: shoots the moon only when its hand is strong, like a careful human.
It counts its queens, kings and aces when the hand is dealt, and again after passing.
With at least STRONG of them it passes and plays like the Shooter bot, until someone
else takes a penalty card (then the moon is lost). Otherwise it plays like the Cautious bot.
Use one Opportunist per seat: it remembers its choice during the hand.
"""

import numpy as np

from src.envs.encoding import encode
from src.opponents.rule_bots import CautiousBot, ShooterBot, rank

QUEEN = 10  # rank of a queen
STRONG = 5  # high cards needed to try for the moon
# Where things sit in the 595 numbers of encode()
MY_HAND = slice(0, 52)  # the cards in its hand
TAKEN = slice(526, 582)  # penalty cards won by me, left, across, right (4 x 14)


class OpportunistBot:
    def __init__(self):
        self.cautious, self.shooter = CautiousBot(), ShooterBot()
        self.shooting = False

    def pick(self, state):
        seen = encode(state, state.current_player())
        hand = np.flatnonzero(seen[MY_HAND])
        if len(hand) == 13:  # a new hand, and again after passing: decide
            self.shooting = sum(rank(card) >= QUEEN for card in hand) >= STRONG
        others_took_points = seen[TAKEN][14:].any()
        bot = self.shooter if self.shooting and not others_took_points else self.cautious
        return bot.pick(state)
