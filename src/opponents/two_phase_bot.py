"""A bot that passes with one bot and plays with another.

For example, in System B's first training steps the opponents pass random cards
and play with a copy of the normal player: TwoPhaseBot(RandomBot(), CopyBot(path))

As HeartsEnv's helper, one part can be None: those moves are left to the bot
being trained. TwoPhaseBot(None, CopyBot(path)): the bot being trained passes.
"""

from src.envs.encoding import is_passing


class TwoPhaseBot:
    def __init__(self, passer, player):
        self.passer = passer
        self.player = player

    def pick(self, state):
        bot = self.passer if is_passing(state) else self.player
        return None if bot is None else bot.pick(state)  # None: the bot being trained moves
