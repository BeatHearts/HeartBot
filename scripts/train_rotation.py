"""Train System B, step 4: the rotation.

Run from the repo root, after the 4 steps in scripts/train_specialist.py:
    .venv/bin/python -m scripts.train_rotation --name b1 --opponents selfplay

--opponents mixed is version 2: in every hand, one of the 3 B copies is swapped for a
rule bot. Use the same choice as for steps 1-3.

Full B games. One part learns at a time, in the order of TURNS, while all the
others stay frozen. The shooter, blocker and moon passer don't learn here: the
selector rarely uses them, so each hand they'd learn from would cost many hands.

Opponents: 3 copies of B (self-play, like A). Each copy's learning part is one of
that part's saved copies (the newest half the time), and its other parts are their
newest versions. Each learning part saves a copy before each of its turns and every
20,000 moves, so the selector's first copy is untrained.

The final parts are saved in runs/<name>/<part>/model.zip, where B loads them from.
The normal player and normal passer from before the rotation are kept as
before_rotation.zip.

What to watch in tensorboard (runs/<name>/<part>/rotation/):
    eval/mean_reward: B against random bots, every 20,000 moves of the learning part.
    A turn shorter than 20,000 moves has no test.
"""

import argparse
import os
import shutil

from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.callbacks import CheckpointCallback, StopTrainingOnMaxEpisodes
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from src.envs.hearts_env import HeartsEnv
from src.envs.selector_env import SelectorEnv
from src.opponents.copy_bot import CopyBot
from src.opponents.copy_pool import CopyPool
from src.opponents.random_bot import RandomBot
from src.opponents.rule_bots import add_rule_bot
from src.ppo import make_ppo
from src.system_b import SPECIALISTS, SystemBBot, load_selector

# The learning part of each turn, and its share of A's training hands
TURNS = [("selector", 0.08), ("normal_player", 0.05), ("normal_passer", 0.02),
         ("selector", 0.06), ("normal_player", 0.05), ("normal_passer", 0.02),
         ("selector", 0.06)]

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--opponents", required=True, choices=["selfplay", "mixed"])
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--net", type=int, default=256)  # units in each of the 2 layers (src/ppo.py)
parser.add_argument("--budget", type=int, default=13_000)  # A's training hands
args = parser.parse_args()

run = f"runs/{args.name}"
if os.path.exists(f"{run}/selector"):
    raise SystemExit(f"{run}/selector already exists: the rotation already ran for this name")


def copies(part):
    return f"{run}/{part}/copies"


def newest(part):
    """The newest saved version of a part, frozen."""
    path = f"{run}/{part}/model.zip"
    return load_selector(path) if part == "selector" else CopyBot(path)


def mix(bots, rng):
    """Version 2 (--opponents mixed): one of these bots is swapped for a rule bot."""
    return add_rule_bot(bots, rng) if args.opponents == "mixed" else bots


def b_bot(parts):
    """A B bot made of the given parts. A missing part is the bot being trained."""
    return SystemBBot(parts.get("selector"), [parts.get(name) for name in SPECIALISTS])


def make_envs(part):
    """The training env and the yardstick env for a turn where `part` learns."""
    frozen = {name: newest(name) for name in ["selector"] + SPECIALISTS if name != part}

    def opponents(rng):  # 3 copies of B: the learning part from its saved copies, the rest newest
        return mix([b_bot({**frozen, part: copy}) for copy in pools[part].pick(rng)], rng)

    random_bots = [RandomBot(1000 + i) for i in range(3)]  # the yardstick's opponents
    if part == "selector":
        specialists = [frozen[name] for name in SPECIALISTS]
        return SelectorEnv(opponents, specialists), SelectorEnv(random_bots, specialists)
    # Our seat is B with the learning part's spot empty. The yardstick gets its own B,
    # because a B bot remembers its last choice in the hand it's playing.
    return HeartsEnv(opponents, helper=b_bot(frozen)), HeartsEnv(random_bots, helper=b_bot(frozen))


def log_to_rotation(model, part):
    model.set_logger(configure(f"{run}/{part}/rotation", ["stdout", "csv", "tensorboard"]))
    return model


pools = {"selector": CopyPool(copies("selector"), load=load_selector),
         "normal_player": CopyPool(copies("normal_player")),
         "normal_passer": CopyPool(copies("normal_passer"))}

learners = {}  # the parts that learn here
for part in ["normal_player", "normal_passer"]:  # they continue from steps 1 and 3
    shutil.copy(f"{run}/{part}/model.zip", f"{run}/{part}/before_rotation.zip")
    model = MaskablePPO.load(f"{run}/{part}/model.zip", seed=None)  # seed=None: see CopyBot
    learners[part] = log_to_rotation(model, part)

for turn, (part, share) in enumerate(TURNS, start=1):
    hands = round(share * args.budget)
    print(f"turn {turn} of {len(TURNS)}: {part}, {hands} hands")
    env, eval_env = make_envs(part)
    if part not in learners:  # the selector's first turn: a new, untrained selector
        learners[part] = log_to_rotation(make_ppo(env, args.seed, net_size=args.net), part)
    model = learners[part]
    model.save(f"{copies(part)}/copy_{model.num_timesteps}_steps")  # a copy before each turn
    model.set_env(env)
    model.get_env().seed(args.seed + turn)  # seeded hands, so a run can be repeated
    eval_env = Monitor(eval_env)
    eval_env.reset(seed=1000)  # the same test deals every turn
    model.learn(total_timesteps=10**9, reset_num_timesteps=False, callback=[
        CheckpointCallback(save_freq=20_000, save_path=copies(part), name_prefix="copy"),
        MaskableEvalCallback(eval_env, eval_freq=20_000, n_eval_episodes=500, deterministic=False),
        StopTrainingOnMaxEpisodes(max_episodes=hands, verbose=1)])
    model.save(f"{run}/{part}/model")

print(f"saved in {run}/")
