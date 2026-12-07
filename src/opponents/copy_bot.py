"""An opponent that plays with a saved copy of our bot. Used for self-play.

It sees only its own seat's 595 numbers, like our bot, so it can't cheat.
One CopyBot can sit in several seats, because it looks up whose turn it is.
"""

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from src.envs.encoding import encoder_for
from src.envs.hearts_env import NUM_CARDS


class FastPolicy:
    """A saved bot's player network, only for picking moves (no learning). Its chances are
    exactly MaskablePPO's, without SB3's per-call overhead (about 2.7x faster per move). That matters
    because frozen copies make 3 of every 4 moves in self-play training."""

    def __init__(self, model):
        self.policy = model.policy  # the networks of a loaded MaskablePPO
        self.observation_space = model.observation_space
        self.policy.set_training_mode(False)

    def probs(self, obs, action_masks):
        """The chance of each choice; 0 for the masked ones."""
        with torch.no_grad():
            features = self.policy.extract_features(torch.as_tensor(obs, dtype=torch.float32)[None])
            logits = self.policy.action_net(self.policy.mlp_extractor.forward_actor(features))[0]
        logits[~torch.as_tensor(action_masks)] = -torch.inf
        return torch.softmax(logits, 0)

    def predict(self, obs, action_masks, deterministic=False):
        """Like MaskablePPO.predict: sample a choice, or take the most likely one."""
        probs = self.probs(obs, action_masks)
        return int(probs.argmax() if deterministic else torch.multinomial(probs, 1)), None


class CopyBot:
    def __init__(self, path, greedy=False):
        # e.g. runs/<name>/model.zip. seed=None: loading must not reset the random numbers,
        # or training would repeat the same "dice rolls" every time a new copy is loaded
        self.model = MaskablePPO.load(path, device="cpu", seed=None)
        self.fast = FastPolicy(self.model)  # picks cards without SB3's per-call overhead
        self.greedy = greedy  # True: always the most likely card (testing only)
        self.encode = encoder_for(self.model.observation_space.shape[0])  # 595 or 1,040 numbers

    def pick(self, state):
        seat = state.current_player()  # it's this bot's turn, so this is its seat
        mask = np.zeros(NUM_CARDS, dtype=bool)
        mask[state.legal_actions()] = True
        # not greedy: sample a card with the bot's chances, like in training
        action, _ = self.fast.predict(self.encode(state, seat), action_masks=mask, deterministic=self.greedy)
        return int(action)
