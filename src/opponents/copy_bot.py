"""An opponent that plays with a saved copy of our bot. Used for self-play.

It sees only its own seat's 595 numbers, like our bot, so it can't cheat.
One CopyBot can sit in several seats, because it looks up whose turn it is.
"""

import numpy as np
from sb3_contrib import MaskablePPO

from src.envs.encoding import encoder_for
from src.envs.hearts_env import NUM_CARDS


class FastPolicy:
    """A saved bot's player network, only for picking moves (no learning), in plain numpy.
    Its chances are MaskablePPO's (2 tanh layers, then a masked softmax), about 6x faster per
    move than SB3. That matters because frozen copies make 3 of every 4 moves in self-play."""

    def __init__(self, model):
        policy = model.policy  # the networks of a loaded MaskablePPO
        layers = [layer for layer in policy.mlp_extractor.policy_net if hasattr(layer, "weight")]
        self.layers = [(l.weight.detach().numpy().T.copy(), l.bias.detach().numpy()) for l in layers + [policy.action_net]]
        self.observation_space = model.observation_space

    def probs(self, obs, action_masks):
        """The chance of each choice; 0 for the masked ones."""
        x = obs
        for w, b in self.layers[:-1]:
            x = np.tanh(x @ w + b)
        w, b = self.layers[-1]
        logits = np.where(action_masks, x @ w + b, -np.inf).astype(np.float64)  # float64: sums to 1 for np.random.choice
        p = np.exp(logits - logits.max())
        return p / p.sum()

    def predict(self, obs, action_masks, deterministic=False):
        """Like MaskablePPO.predict: sample a choice, or take the most likely one."""
        p = self.probs(obs, action_masks)
        return int(p.argmax() if deterministic else np.random.choice(len(p), p=p)), None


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
