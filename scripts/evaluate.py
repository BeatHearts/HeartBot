"""Fair evaluation: every bot plays the same deals, each deal 4 times (once in every seat).

Run from the repo root, for example:
    .venv/bin/python -m scripts.evaluate --bots selfplay fewer_reads random

Bots: a run name (uses runs/<name>/model.zip) or "random" (a random player).
Trained bots sample their cards, like in training.
Opponents (--opponents): random = 3 random bots, ismcts = 3 IS-MCTS search bots
(validation only: about 30 minutes for 1000 deals).
The result is printed and saved to runs/eval/<bots>_against_<opponents>.txt
"""

import argparse
import os

import numpy as np
import torch

from src.evaluation import evaluate
from src.opponents.copy_bot import CopyBot
from src.opponents.ismcts_bot import ismcts_bot
from src.opponents.random_bot import RandomBot

parser = argparse.ArgumentParser()
parser.add_argument("--bots", nargs="+", required=True)
parser.add_argument("--opponents", default="random", choices=["random", "ismcts"])
parser.add_argument("--deals", type=int, default=1000)  # each deal is played 4 times
args = parser.parse_args()

SEEDS = range(100_000, 100_000 + args.deals)  # training never uses these deals


def load_bot(name):
    return RandomBot(seed=0) if name == "random" else CopyBot(f"runs/{name}/model.zip")


def make_opponents():
    # new opponents for every bot, so every bot meets them in the same starting state
    if args.opponents == "ismcts":
        return [ismcts_bot(seed) for seed in (101, 102, 103)]
    return [RandomBot(seed) for seed in (101, 102, 103)]


points = {}  # bot name -> its average points in each deal (over the 4 seats)
for name in args.bots:
    print(f"evaluating {name}...")
    torch.manual_seed(0)  # trained bots sample cards: same random numbers for every bot
    points[name] = evaluate(load_bot(name), make_opponents(), SEEDS).mean(axis=1)


def summary(p):
    # ± is the standard error: how far off the average could be by luck
    return f"{p.mean():.2f} ± {p.std() / np.sqrt(len(p)):.2f}"


first = args.bots[0]
lines = [f"{args.deals} deals x 4 seats, against {args.opponents} opponents",
         "points per hand (lower is better):"]
lines += [f"  {name}: {summary(p)}" for name, p in points.items()]
if len(args.bots) > 1:
    lines.append("differences (same deals):")
    lines += [f"  {name} - {first}: {summary(points[name] - points[first])}" for name in args.bots[1:]]

print("\n".join(lines))
os.makedirs("runs/eval", exist_ok=True)
with open(f"runs/eval/{'_vs_'.join(args.bots)}_against_{args.opponents}.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
