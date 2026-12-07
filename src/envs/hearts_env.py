"""Hearts as a Gymnasium environment, so MaskablePPO can train on it.

OpenSpiel runs the game. Our bot sits in a random seat each hand, and the
other three seats are plug-in opponents (anything with a pick(state) method).
Opponents get the full state, so they must only use what their seat may know.
To PPO it looks like a one-player game: see 595 numbers, pick a card, and get
a reward when the hand ends.

For System B, the bot being trained may make only some of our moves.
A helper bot makes the others: its pick returns None for the moves the bot
being trained makes. For example TwoPhaseBot(RandomBot(), None) passes for it.
"""

import gymnasium as gym
import numpy as np
import pyspiel

from src.envs.encoding import BIG_SIZE, ENCODING_SIZE, encode, encode_big
from src.envs.rewards import normal_reward

NUM_CARDS = 52


class HeartsEnv(gym.Env):
    def __init__(self, opponents, reward=normal_reward, helper=None, big=False):
        # opponents: a list of 3 bots, or a function that picks 3 bots for each new hand.
        # The first sits on our left, the second across, the third on our right.
        # reward: reward(state, seat), given when the hand ends (src/envs/rewards.py).
        # helper: a bot that makes some of our moves. Its pick returns None for the moves
        # the bot being trained makes. No helper: the bot being trained makes them all.
        self.opponents = opponents
        self.reward = reward
        self.helper = helper
        # big: the bot being trained sees 1,040 numbers instead of 595 (--big-input, encode_big)
        self.encode = encode_big if big else encode
        self.game = pyspiel.load_game("hearts")
        self.observation_space = gym.spaces.Box(0, 1, (BIG_SIZE if big else ENCODING_SIZE,), np.float32)
        # Passing and playing both pick a card, so one action per card
        self.action_space = gym.spaces.Discrete(NUM_CARDS)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)  # sets up self.np_random
        while True:  # a hand where the bot being trained never moves (a passer, with no passing): deal again
            self.me = int(self.np_random.integers(4))
            bots = self.opponents(self.np_random) if callable(self.opponents) else self.opponents
            if len(bots) != 3:
                raise ValueError("need exactly 3 opponents")
            self.bot_at = {(self.me + 1 + i) % 4: bot for i, bot in enumerate(bots)}
            self.state = self.game.new_initial_state()
            self._play_until_our_turn()
            if not self.state.is_terminal():
                return self._obs(), {}

    def step(self, action):
        action = int(action)
        if action not in self.state.legal_actions():
            raise ValueError(f"illegal card {action}")
        self.state.apply_action(action)
        self._play_until_our_turn()

        if self.state.is_terminal():
            reward = self.reward(self.state, self.me)
            return np.zeros(self.observation_space.shape, np.float32), reward, True, False, {}
        return self._obs(), 0.0, False, False, {}

    def _obs(self):
        # What the bot being trained sees: our 595 numbers
        return self.encode(self.state, self.me)

    def action_masks(self):
        # MaskablePPO calls this to know which cards are legal right now
        mask = np.zeros(NUM_CARDS, dtype=bool)
        mask[self.state.legal_actions()] = True
        return mask

    def _play_until_our_turn(self):
        # Deal the cards and let the other bots move, until the bot being trained moves or the hand ends
        while not self.state.is_terminal():
            if self.state.is_chance_node():
                actions, probs = zip(*self.state.chance_outcomes())
                action = int(self.np_random.choice(actions, p=probs))
            elif self.state.current_player() != self.me:
                action = self.bot_at[self.state.current_player()].pick(self.state)
            else:  # our move: the helper makes it, unless it leaves it to the bot being trained
                action = self.helper.pick(self.state) if self.helper else None
                if action is None:
                    return
            self.state.apply_action(action)
