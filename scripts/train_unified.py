"""Train System A (one PPO bot).

Run from the repo root, for example:
    .venv/bin/python -m scripts.train_unified --name selfplay --opponents selfplay

Opponents (--opponents):
    random    3 random bots, only to test that training works
    selfplay  3 saved copies of our bot, picked again each hand (src/opponents/copy_pool.py)

Everything for a run is saved in runs/<name>/: the bot (model.zip), the numbers
for each round (progress.csv), the curves for tensorboard, and a copy of the bot
every 20,000 moves (copies/).

What to watch in tensorboard:
    eval/mean_reward: every 20,000 moves our bot plays 500 hands against 3 random
    bots. It should climb from about -0.26 (random play). In self-play this is the
    curve that shows progress: rollout/ep_rew_mean stays near -0.25 there, because
    the opponents get better too.
    train/approx_kl should stay around 0.01-0.05.

To see the curves, run this in a second terminal and open http://localhost:6006
    .venv/bin/tensorboard --logdir runs
"""

import argparse
import os

from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from src.envs.hearts_env import HeartsEnv
from src.opponents.copy_pool import CopyPool
from src.opponents.random_bot import RandomBot

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--opponents", required=True, choices=["random", "selfplay"])
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--steps", type=int, default=200_000)  # our bot's moves, about 13,000 hands
args = parser.parse_args()

folder = f"runs/{args.name}"
if os.path.exists(folder):
    # otherwise copies left from an old run would be picked as opponents
    raise SystemExit(f"{folder} already exists: pick a new --name or delete it")
copies = f"{folder}/copies"  # copy_0_steps.zip, copy_20000_steps.zip, ...

if args.opponents == "random":
    env = HeartsEnv([RandomBot(args.seed + i) for i in (1, 2, 3)])
else:
    env = HeartsEnv(CopyPool(copies).pick)

model = MaskablePPO(
    "MlpPolicy",
    env,
    gamma=1.0,  # no discount: every move is judged by the final score
    n_epochs=4,  # read each round 4 times, not the default 10, which changed the bot too much
    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),  # player and guesser
    seed=args.seed,
    verbose=1,
)
model.set_logger(configure(folder, ["stdout", "csv", "tensorboard"]))

model.save(f"{copies}/copy_0_steps")  # the untrained bot is the first copy
save_copies = CheckpointCallback(save_freq=20_000, save_path=copies, name_prefix="copy")

# Fixed yardstick: every 20k moves, play 500 hands against 3 random bots (eval/mean_reward)
eval_env = Monitor(HeartsEnv([RandomBot(1000 + i) for i in range(3)]))  # Monitor counts the points
eval_env.reset(seed=1000)  # the same test deals in every run
evaluate = MaskableEvalCallback(eval_env, eval_freq=20_000, n_eval_episodes=500,
                                deterministic=False)  # sample cards, like in training

model.learn(total_timesteps=args.steps, callback=[save_copies, evaluate])
model.save(f"{folder}/model")
print(f"saved to {folder}/model.zip")
