import numpy as np
import pyspiel

from src.envs.encoding import is_passing
from src.evaluation import deal, play
from src.opponents.random_bot import RandomBot
from src.system_b import SystemBBot


class FakeSelector:
    """Picks a random allowed specialist, and remembers what it saw and picked."""

    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.seen = []  # (marker of the last choice, choice)

    def predict(self, obs, action_masks, deterministic):
        choice = self.rng.choice(np.flatnonzero(action_masks))
        self.seen.append((obs[-5:], choice))
        return choice, None


class Spy(RandomBot):
    """A random bot that remembers the seat and phase of each of its moves."""

    def __init__(self, seed):
        super().__init__(seed)
        self.moves = []

    def pick(self, state):
        self.moves.append((state.current_player(), is_passing(state)))
        return super().pick(state)


def test_specialists_get_the_right_moves():
    # one B bot in all 4 seats
    spies = [Spy(i) for i in range(5)]
    bot = SystemBBot(FakeSelector(), spies)
    passers, players = spies[:2], spies[2:]
    game = pyspiel.load_game("hearts")
    for seed in range(20):
        for spy in spies:
            spy.moves = []
        play(deal(game, seed), {seat: bot for seat in range(4)})
        assert all(passing for spy in passers for _, passing in spy.moves)
        assert not any(passing for spy in players for _, passing in spy.moves)
        for seat in range(4):
            # one passer makes all 3 of the seat's passes, the players make its 13 plays
            passes = [spy.moves.count((seat, True)) for spy in passers]
            assert sorted(passes) in ([0, 0], [0, 3])
            assert sum(spy.moves.count((seat, False)) for spy in players) == 13


def test_selector_sees_its_last_choice():
    # the B bot in seat 0, random bots in the others
    selector = FakeSelector()
    bot = SystemBBot(selector, [RandomBot(i) for i in range(5)])
    game = pyspiel.load_game("hearts")
    for seed in range(20):
        selector.seen = []
        play(deal(game, seed), {0: bot, 1: RandomBot(11), 2: RandomBot(12), 3: RandomBot(13)})
        markers, choices = zip(*selector.seen)
        assert len(choices) in (13, 14)  # 13 tricks, plus 1 passer choice if the hand has passing
        assert not markers[0].any()  # a new hand starts with an empty marker
        for marker, previous in zip(markers[1:], choices[:-1]):
            assert marker[previous] == 1 and marker.sum() == 1
