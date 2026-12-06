"""OpenSpiel's IS-MCTS search bot, as an opponent. For validation only.

Before each card it plays out 100 random futures of the hand, guessing the hidden
cards from what its seat knows, and picks the card that did best. OpenSpiel's
version crashes when asked to pass in Hearts, so the Cautious bot passes for it.
"""

import numpy as np
import pyspiel
from open_spiel.python.algorithms import ismcts, mcts

from src.opponents.rule_bots import CautiousBot
from src.opponents.two_phase_bot import TwoPhaseBot

SIMULATIONS = 100  # futures per card. Measured: 1.3-1.8 points per hand against random bots
UCT_C = 2.0  # how much it explores. The value OpenSpiel's MCTS example uses (40 did no better)

_game = pyspiel.load_game("hearts")


class ISMCTSPlayer:
    """Plays cards with IS-MCTS. It can't pass."""

    def __init__(self, seed):
        rng = np.random.RandomState(seed)
        evaluator = mcts.RandomRolloutEvaluator(n_rollouts=1, random_state=rng)  # random futures
        self.bot = ismcts.ISMCTSBot(_game, evaluator, uct_c=UCT_C, max_simulations=SIMULATIONS,
                                    random_state=rng)

    def pick(self, state):
        return int(self.bot.step(state))


def ismcts_bot(seed):
    """The validation bot: the Cautious bot passes, IS-MCTS plays."""
    return TwoPhaseBot(CautiousBot(), ISMCTSPlayer(seed))
