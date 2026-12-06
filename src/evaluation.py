"""Fair evaluation: every deal is played 4 times, with the tested bot in each seat.

So the bot plays all 4 hands of each deal, and card luck cancels out.
Bots are anything with a pick(state) method. The 3 opponents sit on the tested
bot's left, across and right, in that order, like in training.
"""

import numpy as np
import pyspiel

from src.envs.scoring import final_penalties


def deal(game, seed):
    """A new hand with the pass direction picked and the cards dealt."""
    rng = np.random.default_rng(seed)
    state = game.new_initial_state()
    while state.is_chance_node():
        actions, probs = zip(*state.chance_outcomes())
        state.apply_action(int(rng.choice(actions, p=probs)))
    return state


def play(state, bot_at):
    """Play the hand to the end. bot_at maps each seat to its bot."""
    while not state.is_terminal():
        state.apply_action(bot_at[state.current_player()].pick(state))
    return final_penalties(state)


def evaluate(bot, opponents, seeds):
    """The bot's points in each deal and seat, as an array of shape (deals, 4)."""
    game = pyspiel.load_game("hearts")
    points = np.zeros((len(seeds), 4))
    for i, seed in enumerate(seeds):
        dealt = deal(game, seed)
        for seat in range(4):
            bot_at = {seat: bot}
            for j, opponent in enumerate(opponents):
                bot_at[(seat + 1 + j) % 4] = opponent
            points[i, seat] = play(dealt.clone(), bot_at)[seat]  # a copy, so every seat gets the same deal
    return points
