"""Train System A (one PPO bot).

Run from the repo root, for example:
    .venv/bin/python -m scripts.train_unified --name selfplay --opponents selfplay

Opponents (--opponents):
    random    3 random bots, only to test that training works
    selfplay  3 saved copies of our bot, picked again each hand (src/opponents/copy_pool.py)
    mixed     version 2: like selfplay, but in every hand one copy is swapped for a rule bot

Training length (--hands) is counted in hands, not moves, so A and B get the same budget.
--big-input: the bot sees 1,040 numbers instead of 595 (encode_big in src/envs/encoding.py).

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

from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.callbacks import CheckpointCallback, StopTrainingOnMaxEpisodes
from stable_baselines3.common.logger import configure
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from src.envs.hearts_env import HeartsEnv
from src.opponents.copy_pool import CopyPool
from src.opponents.random_bot import RandomBot
from src.opponents.rule_bots import add_rule_bot
from src.ppo import make_ppo

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--opponents", required=True, choices=["random", "selfplay", "mixed"])
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--net", type=int, default=256)  # units in each of the 2 layers (src/ppo.py)
parser.add_argument("--hands", type=int, default=13_000)  # about 200,000 moves, like our test runs
parser.add_argument("--big-input", action="store_true")  # 1,040 numbers instead of 595
args = parser.parse_args()

folder = f"runs/{args.name}"
if os.path.exists(folder):
    # otherwise copies left from an old run would be picked as opponents
    raise SystemExit(f"{folder} already exists: pick a new --name or delete it")
copies = f"{folder}/copies"  # copy_0_steps.zip, copy_20000_steps.zip, ...

pool = CopyPool(copies)
if args.opponents == "random":
    opponents = [RandomBot(args.seed + i) for i in (1, 2, 3)]
elif args.opponents == "selfplay":
    opponents = pool.pick
else:
    opponents = lambda rng: add_rule_bot(pool.pick(rng), rng)

# 8 games side by side: SB3 picks our moves in all 8 with one network call (faster).
# Rounds are 16,384 moves (2,048 per game). SB3's callbacks count steps of all 8 at once.
GAMES = 8
env = make_vec_env(lambda: HeartsEnv(opponents, big=args.big_input), n_envs=GAMES)
model = make_ppo(env, args.seed, n_steps=16_384 // GAMES, net_size=args.net)  # the PPO settings are in src/ppo.py
model.set_logger(configure(folder, ["stdout", "csv", "tensorboard"]))

model.save(f"{copies}/copy_0_steps")  # the untrained bot is the first copy
save_copies = CheckpointCallback(save_freq=20_000 // GAMES, save_path=copies, name_prefix="copy")

# Fixed yardstick: every 20k moves, play 500 hands against 3 random bots (eval/mean_reward)
eval_env = Monitor(HeartsEnv([RandomBot(1000 + i) for i in range(3)], big=args.big_input))  # Monitor counts the points
eval_env.reset(seed=1000)  # the same test deals in every run
# (long runs test less often: every hands/10 moves, so 1M hands get the same 150 tests as 200k)
evaluate = MaskableEvalCallback(eval_env, eval_freq=max(20_000, args.hands // 10) // GAMES, n_eval_episodes=500,
                                deterministic=False)  # sample cards, like in training

# Stop after --hands finished hands. The move limit (16 per hand at most) is never reached first;
# it tells PPO how far along training is, for the falling learning rate.
stop = StopTrainingOnMaxEpisodes(max_episodes=args.hands // GAMES, verbose=1)  # SB3 counts hands per game
model.learn(total_timesteps=16 * args.hands, callback=[save_copies, evaluate, stop])
model.save(f"{folder}/model")
print(f"saved to {folder}/model.zip")
