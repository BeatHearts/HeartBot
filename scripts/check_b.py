"""Check how System B uses its specialists, with B in all 4 seats.

Run from the repo root, on a run where the rotation is done:
    .venv/bin/python -m scripts.check_b --name b1

Prints how often the selector picks each passer (in hands with passing) and each
player (per trick), and how often someone takes all 26 (a moon). If the blocker is
almost never picked, we add opponents that sometimes go for the moon on purpose.
"""

import argparse

import pyspiel
import torch

from src.envs.scoring import moon_shooter
from src.evaluation import deal, play
from src.system_b import PASSERS, PLAYERS, SPECIALISTS, SystemBBot


class Counter:
    """Wraps a specialist and counts its moves."""

    def __init__(self, bot):
        self.bot = bot
        self.moves = 0

    def pick(self, state):
        self.moves += 1
        return self.bot.pick(state)


parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--hands", type=int, default=1000)
args = parser.parse_args()

b = SystemBBot.from_run(f"runs/{args.name}")
b.specialists = [Counter(bot) for bot in b.specialists]
game = pyspiel.load_game("hearts")
torch.manual_seed(0)  # the same numbers every time
moons = 0
for seed in range(args.hands):
    penalties = play(deal(game, seed), {seat: b for seat in range(4)})
    moons += moon_shooter(penalties) is not None


def shares(group):
    # A passer makes all 3 passes of a hand, so its share of passes = its share of picks
    moves = [b.specialists[i].moves for i in group]
    return ", ".join(f"{SPECIALISTS[i]} {100 * m / sum(moves):.0f}%" for i, m in zip(group, moves))


print(f"passing: {shares(PASSERS)}")
print(f"playing: {shares(PLAYERS)}")
print(f"moons: {100 * moons / args.hands:.1f}% of hands")
