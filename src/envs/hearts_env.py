"""Hearts as a Gymnasium environment, so MaskablePPO can train on it.

OpenSpiel runs the game. Our bot sits in a random seat each hand, and the
other three seats are plug-in opponents (anything with a pick(state) method).
Opponents get the full state, so they must only use what their seat may know.
To PPO it looks like a one-player game: see 595 numbers, pick a card, and get
a reward when the hand ends.

For System B, the bot being trained can make only the passing moves or only the
playing moves. A helper bot then makes our seat's other moves.
"""

import gymnasium as gym
import numpy as np
import pyspiel

from src.envs.encoding import ENCODING_SIZE, encode, is_passing
from src.envs.rewards import normal_reward

NUM_CARDS = 52


class HeartsEnv(gym.Env):
    def __init__(self, opponents, reward=normal_reward, passer=None, player=None):
        # opponents: a list of 3 bots, or a function that picks 3 bots for each new hand.
        # The first sits on our left, the second across, the third on our right.
        # reward: reward(state, seat), given when the hand ends (src/envs/rewards.py).
        # passer / player: a bot that makes our seat's passing / playing moves,
        # so the bot being trained only plays / only passes.
        if passer is not None and player is not None:
            raise ValueError("give a passer or a player, not both")
        self.opponents = opponents
        self.reward = reward
        self.passer = passer
        self.player = player
        self.game = pyspiel.load_game("hearts")
        self.observation_space = gym.spaces.Box(0, 1, (ENCODING_SIZE,), np.float32)
        # Passing and playing both pick a card, so one action per card
        self.action_space = gym.spaces.Discrete(NUM_CARDS)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)  # sets up self.np_random
        while True:  # a hand with no passing has no moves for a passer: deal again
            self.me = int(self.np_random.integers(4))
            bots = self.opponents(self.np_random) if callable(self.opponents) else self.opponents
            if len(bots) != 3:
                raise ValueError("need exactly 3 opponents")
            self.bot_at = {(self.me + 1 + i) % 4: bot for i, bot in enumerate(bots)}
            self.bot_at[self.me] = self.passer or self.player  # our moves the trained bot doesn't make
            self.state = self.game.new_initial_state()
            self._play_until_our_turn()
            if not self.state.is_terminal():
                return encode(self.state, self.me), {}

    def step(self, action):
        action = int(action)
        if action not in self.state.legal_actions():
            raise ValueError(f"illegal card {action}")
        self.state.apply_action(action)
        self._play_until_our_turn()

        if self.state.is_terminal():
            reward = self.reward(self.state, self.me)
            return np.zeros(ENCODING_SIZE, np.float32), reward, True, False, {}
        return encode(self.state, self.me), 0.0, False, False, {}

    def action_masks(self):
        # MaskablePPO calls this to know which cards are legal right now
        mask = np.zeros(NUM_CARDS, dtype=bool)
        mask[self.state.legal_actions()] = True
        return mask

    def _our_turn(self):
        # Is it a move the bot being trained makes?
        if self.state.current_player() != self.me:
            return False
        helper = self.passer if is_passing(self.state) else self.player
        return helper is None

    def _play_until_our_turn(self):
        # Deal the cards and let the other bots move until it's our turn or the hand ends
        while not self.state.is_terminal() and not self._our_turn():
            if self.state.is_chance_node():
                actions, probs = zip(*self.state.chance_outcomes())
                self.state.apply_action(int(self.np_random.choice(actions, p=probs)))
            else:
                bot = self.bot_at[self.state.current_player()]
                self.state.apply_action(bot.pick(self.state))
