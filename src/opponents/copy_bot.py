"""An opponent that plays with a saved copy of our bot. Used for self-play.

It sees only its own seat's 595 numbers, like our bot, so it can't cheat.
One CopyBot can sit in several seats, because it looks up whose turn it is.
"""

import numpy as np
from sb3_contrib import MaskablePPO

from src.envs.encoding import encode
from src.envs.hearts_env import NUM_CARDS


class CopyBot:
    def __init__(self, path, greedy=False):
        # e.g. runs/<name>/model.zip. seed=None: loading must not reset the random numbers,
        # or training would repeat the same "dice rolls" every time a new copy is loaded
        self.model = MaskablePPO.load(path, device="cpu", seed=None)
        self.greedy = greedy  # True: always the most likely card (testing only)

    def pick(self, state):
        seat = state.current_player()  # it's this bot's turn, so this is its seat
        mask = np.zeros(NUM_CARDS, dtype=bool)
        mask[state.legal_actions()] = True
        # not greedy: sample a card with the bot's chances, like in training
        action, _ = self.model.predict(encode(state, seat), action_masks=mask, deterministic=self.greedy)
        return int(action)
