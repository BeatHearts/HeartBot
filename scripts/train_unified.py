"""Train System A (one PPO bot) against 3 random bots.

Run from the repo root, for example:
    .venv/bin/python -m scripts.train_unified --name unified

Everything for a run is saved in runs/<name>/: the bot (model.zip), the numbers
for each round (progress.csv) and the curves for tensorboard.
Watch rollout/ep_rew_mean: random play gets about -0.25 and it should climb.
Watch train/approx_kl too: it should stay around 0.01-0.05.

To see the curves, run this in a second terminal and open http://localhost:6006
    .venv/bin/tensorboard --logdir runs
"""

import argparse

from sb3_contrib import MaskablePPO
from stable_baselines3.common.logger import configure

from src.envs.hearts_env import HeartsEnv
from src.opponents.random_bot import RandomBot

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--steps", type=int, default=200_000)  # our bot's moves, about 13,000 hands
args = parser.parse_args()

env = HeartsEnv([RandomBot(args.seed + i) for i in (1, 2, 3)])

model = MaskablePPO(
    "MlpPolicy",
    env,
    gamma=1.0,  # no discount: every move is judged by the final score
    n_epochs=4,  # read each round 4 times, not the default 10, which changed the bot too much
    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),  # player and guesser
    seed=args.seed,
    verbose=1,
)

folder = f"runs/{args.name}"
model.set_logger(configure(folder, ["stdout", "csv", "tensorboard"]))
model.learn(total_timesteps=args.steps)
model.save(f"{folder}/model")
print(f"saved to {folder}/model.zip")
