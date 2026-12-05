"""A bot that plays a random legal move. Used to test the wrapper.

Every opponent has a pick(state) method that returns its move.
"""

import random


class RandomBot:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def pick(self, state):
        return self.rng.choice(state.legal_actions())
