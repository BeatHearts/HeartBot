"""The env for training System B's selector, in the rotation.

Our seat is a whole B bot, and the bot being trained is its selector. Each of its
moves picks a specialist, and that specialist then picks the card. Passes 2 and 3
go to the passer it picked for pass 1. The reward is A's: -points / 26.
"""

import gymnasium as gym
import numpy as np

from src.envs.encoding import ENCODING_SIZE, encode
from src.envs.hearts_env import HeartsEnv
from src.system_b import SPECIALISTS, SystemBBot, selector_mask, selector_obs


class SelectorEnv(HeartsEnv):
    def __init__(self, opponents, specialists):
        # specialists: the 5 frozen specialists, in the order of SPECIALISTS.
        # The helper is B with no selector, so it leaves every choice to the bot being trained.
        super().__init__(opponents, helper=SystemBBot(None, specialists))
        self.observation_space = gym.spaces.Box(0, 1, (ENCODING_SIZE + len(SPECIALISTS),), np.float32)
        self.action_space = gym.spaces.Discrete(len(SPECIALISTS))

    def step(self, action):
        action = int(action)
        if not self.action_masks()[action]:
            raise ValueError(f"can't pick {SPECIALISTS[action]} now")
        self.helper.last[self.me] = action  # remember the choice for the next marker
        card = self.helper.specialists[action].pick(self.state)  # the chosen specialist picks the card
        return super().step(card)

    def action_masks(self):
        # MaskablePPO calls this: only the passers while passing, only the players after
        return selector_mask(self.state)

    def _obs(self):
        # The 595 numbers plus a marker of the selector's last choice in this hand
        return selector_obs(encode(self.state, self.me), self.helper.last[self.me])
