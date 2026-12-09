"""A table of 4 different players. Each deal is played in all 24 seatings, so every player sits
in every seat with every neighbor order (who passes to whom), and card and seat luck cancel out.

Run from the repo root with the xinxin build (../open_spiel_xinxin/venv/bin/python), for example:
    python -m scripts.table --name 1m --players xinxin500 xinxin50 orcd_1m/a_v1_s1_small orcd_1m/b_v1_s1
Players: "xinxin<runs>" (xinxin with that search size), "random", or a run name (A or B).
--greedy: trained players always play their most likely card (B: its selector too).
--part i --parts n: this process plays every n-th deal, starting at deal i. Each part saves
after every deal to runs/eval/table/<name>_part<i>of<n>.npy, and running it again continues
where it stopped. --merge prints the table from all the parts (saved to runs/eval/table/<name>.txt).
"""

import argparse
import glob
import itertools
import os

import numpy as np
import pyspiel
import torch

from src.evaluation import deal, play
from src.opponents.copy_bot import CopyBot
from src.opponents.random_bot import RandomBot
from src.system_b import SystemBBot

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--players", nargs=4)
parser.add_argument("--deals", type=int, default=500)
parser.add_argument("--greedy", action="store_true")
parser.add_argument("--part", type=int, default=0)
parser.add_argument("--parts", type=int, default=1)
parser.add_argument("--merge", action="store_true")
args = parser.parse_args()
os.makedirs("runs/eval/table", exist_ok=True)


def load_player(name):
    if name.startswith("xinxin"):
        from src.opponents.xinxin_bot import XinxinBot  # only the xinxin build has it
        return XinxinBot(int(name[len("xinxin"):]))
    if name == "random":
        return RandomBot(seed=0)
    if os.path.exists(f"runs/{name}/selector/model.zip"):  # a System B run
        return SystemBBot.from_run(f"runs/{name}", args.greedy)
    return CopyBot(f"runs/{name}/model.zip", args.greedy)


def summary(p):
    # ± is the standard error over deals: how far off the average could be by card luck
    return f"{p.mean():.2f} ± {p.std() / np.sqrt(len(p)):.2f}"


if args.merge:
    paths = sorted(glob.glob(f"runs/eval/table/{args.name}_part*of*.npy"))
    points = np.concatenate([np.load(p) for p in paths])  # (deals, 24 seatings, 4 players)
    per_deal = points.mean(axis=1)  # each player's average over the 24 seatings
    names = open(f"runs/eval/table/{args.name}_players.txt").read().split()
    lines = [f"{len(points)} deals x 24 seatings" + (", greedy" if "greedy" in args.name else ""),
             "points per hand (lower is better):"]
    lines += [f"  {n}: {summary(per_deal[:, i])}" for i, n in enumerate(names)]
    print("\n".join(lines))
    open(f"runs/eval/table/{args.name}.txt", "w").write("\n".join(lines) + "\n")
    raise SystemExit

open(f"runs/eval/table/{args.name}_players.txt", "w").write(" ".join(args.players) + "\n")
game = pyspiel.load_game("hearts")
torch.manual_seed(args.part)  # trained players sample cards
players = [load_player(name) for name in args.players]
seatings = list(itertools.permutations(range(4)))  # seating[seat] = the player in that seat
seeds = range(100_000, 100_000 + args.deals)[args.part::args.parts]  # our test deals
path = f"runs/eval/table/{args.name}_part{args.part}of{args.parts}.npy"
done = list(np.load(path)) if os.path.exists(path) else []  # continue after a stop
for seed in seeds[len(done):]:
    dealt = deal(game, seed)
    points = np.zeros((len(seatings), 4))  # seating, player
    for k, seating in enumerate(seatings):
        result = play(dealt.clone(), {seat: players[p] for seat, p in enumerate(seating)})
        for seat, p in enumerate(seating):
            points[k, p] = result[seat]
    done.append(points)
    np.save(path + ".tmp.npy", np.array(done))
    os.replace(path + ".tmp.npy", path)  # never a half-written file
print(f"part {args.part} of {args.parts}: {len(done)} deals done")
