"""A part of System B that learns while it plays, so all 6 parts learn from the same hands.

SB3's learn() needs one env per model, but in train_b_together the 6 parts of one B
share every hand. So a Learner collects its own moves the way SB3's collect_rollouts
does (the same policy call and rollout buffer), and runs SB3's own PPO update, train(),
each time its buffer is full. The PPO math is all SB3's; only the collecting is ours.

In SystemBBot, a Learner can be a specialist (pick) or the selector (predict).
"""

import numpy as np
import torch

from src.envs.encoding import encoder_for
from src.envs.hearts_env import NUM_CARDS
from src.opponents.copy_bot import FastPolicy, forward, numpy_layers


class Learner:
    def __init__(self, model):
        self.model = model  # a MaskablePPO from make_ppo, with a logger set (set_logger)
        self.hand = []  # this hand's moves: (obs, action, value guess, log_prob, mask)
        self.encode = encoder_for(model.observation_space.shape[0])  # 595 or 1,040 numbers
        model.policy.set_training_mode(False)
        # the networks in numpy, as views of the weights, so they follow training (4x faster than SB3)
        self.player = FastPolicy(model, live=True)
        self.guesser = numpy_layers(model.policy.mlp_extractor.value_net, model.policy.value_net, live=True)

    @property
    def observation_space(self):  # SystemBBot reads it to pick the selector's encoding
        return self.model.observation_space

    def predict(self, obs, action_masks, deterministic=False):
        """Like MaskablePPO.predict, but it always samples, and remembers the move."""
        p = self.player.probs(obs, action_masks)
        action = np.random.choice(len(p), p=p)
        value = torch.as_tensor(forward(self.guesser, obs))[None]  # torch, like policy(obs) gives SB3's buffer
        log_prob = torch.tensor([np.log(p[action])], dtype=torch.float32)
        self.hand.append((obs, np.array([action]), value, log_prob, action_masks))
        return int(action), None

    def pick(self, state):
        """As a specialist: pick a card, like CopyBot."""
        mask = np.zeros(NUM_CARDS, dtype=bool)
        mask[state.legal_actions()] = True
        return self.predict(self.encode(state, state.current_player()), mask)[0]

    def end_hand(self, reward):
        """Put this hand's moves in the buffer, with the reward on the last one.
        No moves in this hand: nothing to do. A full buffer: one PPO update."""
        buffer = self.model.rollout_buffer
        for i, (obs, action, value, log_prob, mask) in enumerate(self.hand):
            last = i == len(self.hand) - 1
            buffer.add(obs[None], action, np.array([reward if last else 0.0]), np.array([i == 0]),
                       value, log_prob, action_masks=mask[None])
            self.model.num_timesteps += 1
            if buffer.full:
                # what comes after this move: the hand's end, or our next move's value guess
                next_value = torch.zeros(1, 1) if last else self.hand[i + 1][2]
                buffer.compute_returns_and_advantage(last_values=next_value, dones=np.array([last]))
                self.model.train()
                self.model.policy.set_training_mode(False)
                self.model.logger.record("time/total_timesteps", self.model.num_timesteps)  # this part's moves
                self.model.logger.dump(self.model.num_timesteps)
                buffer.reset()
        self.hand = []
