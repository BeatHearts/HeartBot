"""Train System B with all 6 parts learning together, from the same hands.

Run from the repo root, for example:
    .venv/bin/python -m scripts.train_b_together --name together/b1 --opponents selfplay

In our seat, B plays as usual: the selector picks a specialist, and it makes the move.
Every part learns from its own moves in every hand (src/learner.py), so no hand is
wasted. (In scripts/train_rotation.py only one part learns at a time.)
All parts start untrained and use A's PPO settings (src/ppo.py).
Rewards: the shooter and the moon passer get moon_reward, the other parts normal_reward.

--budget: training hands, like A's. Every hand trains all 6 parts.
--big-input: every part sees 1,040 numbers instead of 595 (encode_big in src/envs/encoding.py).
--opponents mixed is version 2: in every hand, one of the 3 B copies is swapped for a rule bot.
--resume: if the run folder exists, continue the run from its newest copy (e.g. after ORCD's
preemptable partition stopped it). A finished run is left alone.

Opponents: 3 copies of the whole B (self-play), saved every COPY_EVERY hands and picked
like A's (src/opponents/copy_pool.py). The first copy is untrained.

The final parts are saved in runs/<name>/<part>/model.zip, where B loads them from,
so scripts/evaluate.py tests it like any B. Each part's PPO numbers are in
runs/<name>/<part>/ (csv and tensorboard). Only the copies the pool can still pick are kept.
"""

import argparse
import glob
import os
import shutil
import zipfile

import numpy as np
import pyspiel
from sb3_contrib import MaskablePPO
from stable_baselines3.common.logger import configure

from src.envs.hearts_env import HeartsEnv
from src.envs.rewards import moon_reward, normal_reward
from src.envs.selector_env import SelectorEnv
from src.evaluation import deal, play
from src.learner import Learner
from src.opponents.copy_pool import RECENT, CopyPool, steps
from src.opponents.rule_bots import add_rule_bot
from src.ppo import make_ppo
from src.system_b import PASSERS, SPECIALISTS, SystemBBot

COPY_EVERY = 1300  # hands between saved copies: about as often as A (every 20,000 moves)
PRINT_EVERY = 1000  # hands between progress lines

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--opponents", required=True, choices=["selfplay", "mixed"])
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--net", type=int, default=256)  # units in each of the 2 layers (src/ppo.py)
parser.add_argument("--budget", type=int, default=13_000)  # training hands, like A's
parser.add_argument("--big-input", action="store_true")  # 1,040 numbers instead of 595
parser.add_argument("--resume", action="store_true")  # continue a stopped run from its newest copy
args = parser.parse_args()

PARTS = ["selector"] + SPECIALISTS
REWARDS = {part: normal_reward for part in PARTS}
REWARDS.update(shooter=moon_reward, moon_passer=moon_reward)

run, copies = f"runs/{args.name}", f"runs/{args.name}/copies"
if all(zipfile.is_zipfile(f"{run}/{part}/model.zip") for part in PARTS):  # (cut off mid-save: not finished)
    raise SystemExit(f"{run} is finished")
if os.path.exists(run) and not args.resume:
    raise SystemExit(f"{run} already exists: pick a new --name, delete it, or add --resume")
for folder in glob.glob(f"{copies}/copy_*_hands"):
    if not all(zipfile.is_zipfile(f"{folder}/{part}/model.zip") for part in PARTS):
        shutil.rmtree(folder)  # cut off in the middle of saving when the run was stopped
saved = sorted(glob.glob(f"{copies}/copy_*_hands"), key=steps)
start = steps(saved[-1]) if saved else 0  # hands already played (--resume)


def new_model(i, part):
    """A new PPO model for one part, logged in runs/<name>/<part>/. After a restart (--resume),
    the part comes from the newest copy instead: networks, optimizer and move count."""
    if saved:
        model = MaskablePPO.load(f"{saved[-1]}/{part}/model.zip", device="cpu", seed=args.seed + i + start)  # new dice
        if os.path.exists(f"{run}/{part}/progress.csv"):  # SB3 would overwrite it
            os.rename(f"{run}/{part}/progress.csv", f"{run}/{part}/progress_until_{start}.csv")
        model.set_logger(configure(f"{run}/{part}", ["csv", "tensorboard"]))
        return model
    # the env only tells PPO the input size and the choices: it's never played
    if part == "selector":
        env = SelectorEnv([None] * 3, [None] * len(SPECIALISTS), big=args.big_input)
    else:
        env = HeartsEnv([None] * 3, big=args.big_input)
    passer = part in [SPECIALISTS[p] for p in PASSERS]
    model = make_ppo(env, args.seed + i, n_steps=4096 if passer else 16_384, net_size=args.net)  # passers: 3 moves a hand
    model.set_logger(configure(f"{run}/{part}", ["csv", "tensorboard"]))
    return model


def save(folder):
    """All 6 parts, laid out like a B run, so SystemBBot.from_run can load them."""
    for part, model in models.items():
        model.save(f"{folder}/{part}/model")


models = {part: new_model(i, part) for i, part in enumerate(PARTS)}
learners = {part: Learner(model) for part, model in models.items()}
b = SystemBBot(learners["selector"], [learners[name] for name in SPECIALISTS])
pool = CopyPool(f"{run}/copies", load=SystemBBot.from_run, pattern="copy_*_hands")

game = pyspiel.load_game("hearts")
rng = np.random.default_rng([args.seed, start])  # a restarted run gets new deals
points = []  # our points in each hand
for hand in range(start, args.budget):
    if hand % COPY_EVERY == 0 and not os.path.exists(f"{copies}/copy_{hand}_hands"):  # (a restart starts at one)
        save(f"{run}/copies/copy_{hand}_hands")
        for old in sorted(glob.glob(f"{run}/copies/copy_*_hands"), key=steps)[:-RECENT]:
            shutil.rmtree(old)  # the pool only picks from the newest copies (a whole B is ~33 MB)
    for model in models.values():  # how far along training is, for the falling learning rate
        model._update_current_progress_remaining(hand, args.budget)
    me = int(rng.integers(4))  # our seat; the opponents sit on our left, across and right
    opponents = pool.pick(rng)
    if args.opponents == "mixed":
        opponents = add_rule_bot(opponents, rng)
    bot_at = {me: b}
    for j, opponent in enumerate(opponents):
        bot_at[(me + 1 + j) % 4] = opponent
    state = deal(game, int(rng.integers(10**6, 2**31)))  # never a test deal (scripts/evaluate.py)
    points.append(play(state, bot_at)[me])
    for part, learner in learners.items():
        learner.end_hand(REWARDS[part](state, me))  # a part with no moves this hand skips it
    if (hand + 1) % PRINT_EVERY == 0:
        print(f"hand {hand + 1}: {np.mean(points[-PRINT_EVERY:]):.2f} points per hand", flush=True)

save(run)
print(f"saved in {run}/")
