"""An opponent that plays with a saved copy of our bot. Used for self-play.

It sees only its own seat's 595 numbers, like our bot, so it can't cheat.
One CopyBot can sit in several seats, because it looks up whose turn it is.
"""

import numpy as np
from sb3_contrib import MaskablePPO

from src.envs.encoding import encoder_for
from src.envs.hearts_env import NUM_CARDS


def numpy_layers(net, last, live=False):
    """An SB3 network (its layers, then `last`) as numpy (weight, bias) pairs. live: views of
    the weights, which follow training (a bit slower than copies, which are for frozen bots)."""
    layers = [layer for layer in net if hasattr(layer, "weight")] + [last]
    return [(l.weight.detach().numpy().T if live else l.weight.detach().numpy().T.copy(), l.bias.detach().numpy())
            for l in layers]


def forward(layers, x):
    """A tanh after every layer but the last, like SB3's MlpPolicy."""
    for w, b in layers[:-1]:
        x = np.tanh(x @ w + b)
    w, b = layers[-1]
    return x @ w + b


class FastPolicy:
    """A bot's player network, only for picking moves, in plain numpy. Its chances are
    MaskablePPO's (2 tanh layers, then a masked softmax), about 6x faster per move than SB3.
    That matters because frozen copies make 3 of every 4 moves in self-play."""

    def __init__(self, model, live=False):
        policy = model.policy  # the networks of a MaskablePPO
        self.layers = numpy_layers(policy.mlp_extractor.policy_net, policy.action_net, live)
        self.observation_space = model.observation_space

    def probs(self, obs, action_masks):
        """The chance of each choice; 0 for the masked ones."""
        logits = np.where(action_masks, forward(self.layers, obs), -np.inf).astype(np.float64)  # float64: sums to 1 for np.random.choice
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
