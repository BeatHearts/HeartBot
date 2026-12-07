"""xinxin, a strong Hearts program, as an opponent. For testing only.

It needs the special OpenSpiel build in ../open_spiel_xinxin: run with
../open_spiel_xinxin/venv/bin/python. Before each move it imagines 20 deals that fit
what its seat has seen (it guesses the hidden cards) and searches each one.

xinxin keeps its own copy of the game and must be told every move, from the deal on.
Our bots only get pick(state), so before each of its moves this wrapper replays the
moves it hasn't seen yet. Use one XinxinBot per seat.
"""

import pyspiel

_game = pyspiel.load_game("hearts")


class XinxinBot:
    def __init__(self, runs=50):
        # runs: search size per imagined deal. 50 is OpenSpiel's default; 500 is stronger, 7x slower
        if not hasattr(pyspiel, "make_xinxin_bot"):
            raise RuntimeError("this OpenSpiel has no xinxin: use ../open_spiel_xinxin/venv/bin/python")
        self.bot = pyspiel.make_xinxin_bot(_game.get_parameters(), uct_num_runs=runs)
        self.known = []  # the moves xinxin knows about in this hand
        self.replay = _game.new_initial_state()  # the hand as xinxin knows it

    def pick(self, state):
        history = state.history()
        if history[:len(self.known)] != self.known:  # a new hand: start over
            self.bot.restart()
            self.known, self.replay = [], _game.new_initial_state()
        for action in history[len(self.known):]:  # tell it the moves it hasn't seen
            self.bot.inform_action(self.replay, self.replay.current_player(), action)
            self.replay.apply_action(action)
            self.known.append(action)
        action = self.bot.step(state)  # xinxin also records its own move
        self.replay.apply_action(action)
        self.known.append(action)
        return action
