"""Fair evaluation: every bot plays the same deals, each deal 4 times (once in every seat).

Run from the repo root, for example:
    .venv/bin/python -m scripts.evaluate --bots selfplay fewer_reads random

Bots: a run name, "random" (a random player) or "xinxin" (xinxin itself, with the same search
size as xinxin opponents; needs the xinxin build). A System A run uses runs/<name>/model.zip;
a System B run (it has a selector/ folder) is loaded as the whole B bot.
Trained bots sample their cards, like in training. With --greedy they always play their most
likely card (B: its selector too), and their result files get "-greedy" after the bot's name.
Opponents (--opponents): random = 3 random bots, ismcts = 3 IS-MCTS search bots
(validation only: about 30 minutes for 1000 deals), xinxin = 3 xinxin bots (testing only;
needs ../open_spiel_xinxin/venv/bin/python, search size --xinxin-runs),
rules = the Low, Cautious and Shooter bots (version 2 trains against them),
opportunist = 3 Opportunist bots (testing only: they shoot the moon with strong hands).
The result is printed and saved to runs/eval/<bots>_against_<opponents>.txt, and each bot's
points in every deal and seat to runs/eval/points/<bot>_against_<opponents>_<deals>.npy
(26 points in a hand means an opponent shot the moon).
"""

import argparse
import os

import numpy as np
import torch

from src.evaluation import evaluate
from src.opponents.copy_bot import CopyBot
from src.opponents.ismcts_bot import ismcts_bot
from src.opponents.random_bot import RandomBot
from src.opponents.rule_bots import CautiousBot, LowBot, ShooterBot
from src.opponents.test_rule_bots import OpportunistBot
from src.opponents.xinxin_bot import XinxinBot
from src.system_b import SystemBBot

parser = argparse.ArgumentParser()
parser.add_argument("--bots", nargs="+", required=True)
parser.add_argument("--opponents", default="random", choices=["random", "ismcts", "xinxin", "rules", "opportunist"])
parser.add_argument("--xinxin-runs", type=int, default=50)  # xinxin's search size
parser.add_argument("--deals", type=int, default=1000)  # each deal is played 4 times
parser.add_argument("--greedy", action="store_true")  # trained bots: the most likely card, no sampling
args = parser.parse_args()

SEEDS = range(100_000, 100_000 + args.deals)  # training never uses these deals


def load_bot(name):
    if name == "random":
        return RandomBot(seed=0)
    if name == "xinxin":  # against xinxin opponents: all 4 players equal, so this is par
        return XinxinBot(args.xinxin_runs)
    if os.path.exists(f"runs/{name}/selector/model.zip"):  # a System B run
        return SystemBBot.from_run(f"runs/{name}", args.greedy)
    return CopyBot(f"runs/{name}/model.zip", args.greedy)


def make_opponents():
    # new opponents for every bot, so every bot meets them in the same starting state
    if args.opponents == "ismcts":
        return [ismcts_bot(seed) for seed in (101, 102, 103)]
    if args.opponents == "xinxin":
        return [XinxinBot(args.xinxin_runs) for _ in range(3)]
    if args.opponents == "rules":
        return [LowBot(), CautiousBot(), ShooterBot()]
    if args.opponents == "opportunist":
        return [OpportunistBot() for _ in range(3)]
    return [RandomBot(seed) for seed in (101, 102, 103)]


# e.g. "xinxin500"; run names can have folders, so "/" becomes "-" in file names
label = args.opponents + (str(args.xinxin_runs) if args.opponents == "xinxin" else "")
# greedy results get their own files, so they never overwrite the sampled ones
tags = [name.replace("/", "-") + ("-greedy" if args.greedy and name not in ("random", "xinxin") else "") for name in args.bots]
os.makedirs("runs/eval/points", exist_ok=True)


points = {}  # bot name -> its average points in each deal (over the 4 seats)
for name, tag in zip(args.bots, tags):
    print(f"evaluating {name}...")
    torch.manual_seed(0)  # trained bots sample cards: same random numbers for every bot
    seats = evaluate(load_bot(name), make_opponents(), SEEDS)  # points in each deal and seat
    np.save(f"runs/eval/points/{tag}_against_{label}_{args.deals}.npy", seats)
    points[name] = seats.mean(axis=1)


def summary(p):
    # ± is the standard error: how far off the average could be by luck
    return f"{p.mean():.2f} ± {p.std() / np.sqrt(len(p)):.2f}"


first = args.bots[0]
lines = [f"{args.deals} deals x 4 seats, against {label} opponents" + (", greedy" if args.greedy else ""),
         "points per hand (lower is better):"]
lines += [f"  {name}: {summary(p)}" for name, p in points.items()]
if len(args.bots) > 1:
    lines.append("differences (same deals):")
    lines += [f"  {name} - {first}: {summary(points[name] - points[first])}" for name in args.bots[1:]]

print("\n".join(lines))
with open(f"runs/eval/{'_vs_'.join(tags)}_against_{label}.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
