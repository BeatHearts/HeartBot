"""System B as one bot: a selector picks which specialist makes each move.

Passing: at the first of our 3 passes, the selector picks the normal or the moon
passer, and that passer makes all 3. Playing: every trick, the selector picks the
normal player, the shooter or the blocker, and that one picks the card.

The selector sees the 595 numbers plus a marker of its last choice in this hand.
At the first trick, that's the passer it picked.

In the rotation, B is HeartsEnv's helper with the learning specialist's spot set
to None: when the selector picks that spot, the bot being trained makes the move.
"""

import numpy as np
from sb3_contrib import MaskablePPO

from src.envs.encoding import encode, encoder_for, is_passing
from src.opponents.copy_bot import CopyBot, FastPolicy

SPECIALISTS = ["normal_passer", "moon_passer", "normal_player", "shooter", "blocker"]
PASSERS, PLAYERS = [0, 1], [2, 3, 4]

# Positions in the 595 numbers (see encode): our hand, and the cards we passed
HAND = slice(0, 52)
PASSED = slice(58, 110)


def selector_obs(numbers, last):
    """The selector's input: the 595 numbers plus a marker of its last choice (if any)."""
    marker = np.zeros(len(SPECIALISTS), np.float32)
    if last is not None:
        marker[last] = 1
    return np.concatenate([numbers, marker])


def load_selector(path):
    """A saved selector, for choosing only (FastPolicy). seed=None: loading must not reset
    the random numbers (see CopyBot)."""
    return FastPolicy(MaskablePPO.load(path, device="cpu", seed=None))


def selector_mask(state):
    """Who the selector may pick now: the passers while passing, otherwise the players."""
    mask = np.zeros(len(SPECIALISTS), dtype=bool)
    mask[PASSERS if is_passing(state) else PLAYERS] = True
    return mask


class SystemBBot:
    def __init__(self, selector, specialists, greedy=False):
        self.selector = selector  # a saved PPO selector, or anything with the same predict (None: the bot being trained)
        self.specialists = specialists  # 5 bots, in the order of SPECIALISTS (None: the bot being trained)
        self.greedy = greedy  # True: the selector always makes its most likely choice (testing only)
        self.last = {}  # seat -> the selector's last choice for that seat in this hand
        space = getattr(selector, "observation_space", None)  # a big selector sees encode_big's numbers
        self.encode = encode if space is None else encoder_for(space.shape[0])

    @classmethod
    def from_run(cls, run, greedy=False):
        """Load the selector and the 5 specialists saved in a run folder. greedy: for all 6 of them."""
        selector = load_selector(f"{run}/selector/model.zip")
        return cls(selector, [CopyBot(f"{run}/{name}/model.zip", greedy) for name in SPECIALISTS], greedy)

    def choose(self, state):
        """Which specialist makes this move, for the seat about to move."""
        seat = state.current_player()
        numbers = self.encode(state, seat)  # the first 595 are encode's in both cases
        if numbers[HAND].sum() == 13 and numbers[PASSED].sum() == 0:
            self.last[seat] = None  # the seat's first move of a new hand
        if is_passing(state) and self.last[seat] is not None:
            return self.last[seat]  # passes 2 and 3: the same passer as pass 1
        if self.selector is None:
            return None  # the selector is the bot being trained: this choice is its move (SelectorEnv)
        obs = selector_obs(numbers, self.last[seat])
        choice, _ = self.selector.predict(obs, action_masks=selector_mask(state), deterministic=self.greedy)
        self.last[seat] = int(choice)
        return self.last[seat]

    def pick(self, state):
        choice = self.choose(state)
        specialist = None if choice is None else self.specialists[choice]
        return None if specialist is None else specialist.pick(state)  # None: the bot being trained moves
