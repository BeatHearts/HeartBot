"""A bot that passes with one bot and plays with another.

For example, in System B's first training steps the opponents pass random cards
and play with a copy of the normal player: TwoPhaseBot(RandomBot(), CopyBot(path))
"""

from src.envs.encoding import is_passing


class TwoPhaseBot:
    def __init__(self, passer, player):
        self.passer = passer
        self.player = player

    def pick(self, state):
        bot = self.passer if is_passing(state) else self.player
        return bot.pick(state)
