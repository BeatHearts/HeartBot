"""Quick check: a trained bot vs a random player, each against 3 random bots.

Both play the same deals (same seeds), so the comparison is fair.
Run from the repo root, for example:
    .venv/bin/python -m scripts.check_unified --name baseline

The result is printed and saved to runs/<name>/check.txt.
"""

import argparse

import numpy as np
from sb3_contrib import MaskablePPO

from src.envs.hearts_env import HeartsEnv
from src.envs.scoring import final_penalties
from src.opponents.random_bot import RandomBot

HANDS = 2000
SEEDS = range(100_000, 100_000 + HANDS)  # training never reset with these seeds

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
args = parser.parse_args()

model = MaskablePPO.load(f"runs/{args.name}/model")
rng = np.random.default_rng(0)


def trained_pick(env, obs):
    # deterministic: always play the card the bot likes most
    action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
    return action


def random_pick(env, obs):
    return rng.choice(np.flatnonzero(env.action_masks()))


def play(pick):
    """Our points in each hand when pick() chooses our cards."""
    env = HeartsEnv([RandomBot(seed) for seed in (101, 102, 103)])
    points = []
    for seed in SEEDS:
        obs, _ = env.reset(seed=seed)  # same seed, same deal and seat
        done = False
        while not done:
            obs, _, done, _, _ = env.step(pick(env, obs))
        points.append(final_penalties(env.state)[env.me])
    return np.array(points)


trained = play(trained_pick)
baseline = play(random_pick)
diff = trained - baseline

# ± is the standard error: how far off the average could be by luck
lines = [f"{name}: {p.mean():.2f} points per hand (± {p.std() / np.sqrt(HANDS):.2f})"
         for name, p in [("trained bot", trained), ("random player", baseline), ("difference", diff)]]
print("\n".join(lines))
with open(f"runs/{args.name}/check.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
