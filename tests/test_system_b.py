import numpy as np
import pyspiel

from src.envs.encoding import is_passing
from src.envs.hearts_env import HeartsEnv
from src.envs.selector_env import SelectorEnv
from src.evaluation import deal, play
from src.opponents.random_bot import RandomBot
from src.system_b import PASSERS, PLAYERS, SPECIALISTS, SystemBBot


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


def test_learner_moves_when_picked():
    # B as the env's helper, with the normal player's spot empty
    learner = SPECIALISTS.index("normal_player")
    specialists = [RandomBot(i) for i in range(5)]
    specialists[learner] = None
    selector = FakeSelector()
    env = HeartsEnv([RandomBot(11), RandomBot(12), RandomBot(13)], helper=SystemBBot(selector, specialists))
    rng = np.random.default_rng(0)
    for seed in range(20):
        selector.seen = []
        env.reset(seed=seed)
        moves, done = 0, False
        while not done:
            moves += 1
            _, _, done, _, _ = env.step(rng.choice(np.flatnonzero(env.action_masks())))
        choices = [choice for _, choice in selector.seen]
        # the bot being trained makes exactly the moves where the selector picked its spot
        assert moves == choices.count(learner) > 0


def test_selector_env():
    spies = [Spy(i) for i in range(5)]
    env = SelectorEnv([RandomBot(11), RandomBot(12), RandomBot(13)], spies)
    rng = np.random.default_rng(0)
    for seed in range(20):
        for spy in spies:
            spy.moves = []
        obs, _ = env.reset(seed=seed)
        assert obs.shape == (600,) and not obs[-5:].any()  # a new hand: no last choice yet
        choices, done = [], False
        while not done:
            if choices:
                assert obs[-5:][choices[-1]] == 1  # it sees its last choice
            choices.append(rng.choice(np.flatnonzero(env.action_masks())))
            obs, _, done, _, _ = env.step(choices[-1])
        assert len(choices) in (13, 14)  # 13 tricks, plus 1 passer choice if the hand has passing
        # each player made exactly the moves it was picked for, and the picked passer made all 3 passes
        assert [len(spies[i].moves) for i in PLAYERS] == [choices.count(i) for i in PLAYERS]
        passes = [3 if len(choices) == 14 and choices[0] == i else 0 for i in PASSERS]
        assert [len(spies[i].moves) for i in PASSERS] == passes
