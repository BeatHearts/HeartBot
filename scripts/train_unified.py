"""Train System A (one PPO bot).

Run from the repo root, for example:
    .venv/bin/python -m scripts.train_unified --name selfplay --opponents selfplay

Opponents (--opponents):
    random    3 random bots, only to test that training works
    selfplay  3 saved copies of our bot, picked again each hand (src/opponents/copy_pool.py)
    mixed     version 2: like selfplay, but in every hand one copy is swapped for a rule bot

Training length (--hands) is counted in hands, not moves, so A and B get the same budget.
--big-input: the bot sees 1,040 numbers instead of 595 (encode_big in src/envs/encoding.py).
--resume: if the run folder exists, continue the run from its newest copy (e.g. after ORCD's
preemptable partition stopped it). A finished run (model.zip saved) is left alone.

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
import glob
import os
import zipfile

from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.callbacks import CheckpointCallback, StopTrainingOnMaxEpisodes
from stable_baselines3.common.logger import configure
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from src.envs.hearts_env import HeartsEnv
from src.opponents.copy_pool import CopyPool, steps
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
parser.add_argument("--resume", action="store_true")  # continue a stopped run from its newest copy
args = parser.parse_args()

folder = f"runs/{args.name}"
copies = f"{folder}/copies"  # copy_0_steps.zip, copy_20000_steps.zip, ...
if zipfile.is_zipfile(f"{folder}/model.zip"):  # (a model cut off mid-save does not count)
    raise SystemExit(f"{folder} is finished")
if os.path.exists(folder) and not args.resume:
    # otherwise copies left from an old run would be picked as opponents
    raise SystemExit(f"{folder} already exists: pick a new --name, delete it, or add --resume")
for path in glob.glob(f"{copies}/*.zip"):
    if not zipfile.is_zipfile(path):
        os.remove(path)  # cut off in the middle of saving when the run was stopped
saved = sorted(glob.glob(f"{copies}/copy_*_steps.zip"), key=steps)

pool = CopyPool(copies)
if args.opponents == "random":
    opponents = [RandomBot(args.seed + i) for i in (1, 2, 3)]
elif args.opponents == "selfplay":
    opponents = pool.pick
else:
    opponents = lambda rng: add_rule_bot(pool.pick(rng), rng)

# 8 games side by side, each in its own process; SB3 picks our moves in all 8 with one network
# call. Rounds are 16,384 moves (2,048 per game). SB3's callbacks count steps of all 8 at once.
# (fork: the game processes start as copies of this one; other ways would run this script again)
GAMES = 8
env = make_vec_env(lambda: HeartsEnv(opponents, big=args.big_input), n_envs=GAMES,
                   vec_env_cls=SubprocVecEnv, vec_env_kwargs=dict(start_method="fork"))
if saved:  # --resume: the newest copy has the networks, the optimizer and the move count
    done = steps(saved[-1])
    model = MaskablePPO.load(saved[-1], env, device="cpu", seed=args.seed + done)  # new dice after a restart
    if os.path.exists(f"{folder}/progress.csv"):
        os.rename(f"{folder}/progress.csv", f"{folder}/progress_until_{done}.csv")  # SB3 would overwrite it
else:
    done = 0
    model = make_ppo(env, args.seed, n_steps=16_384 // GAMES, net_size=args.net)  # the PPO settings are in src/ppo.py
    model.save(f"{copies}/copy_0_steps")  # the untrained bot is the first copy
model.set_logger(configure(folder, ["stdout", "csv", "tensorboard"]))
save_copies = CheckpointCallback(save_freq=20_000 // GAMES, save_path=copies, name_prefix="copy")

# Fixed yardstick: every 20k moves, play 500 hands against 3 random bots (eval/mean_reward)
eval_env = Monitor(HeartsEnv([RandomBot(1000 + i) for i in range(3)], big=args.big_input))  # Monitor counts the points
eval_env.reset(seed=1000)  # the same test deals in every run
# (long runs test less often: every hands/10 moves, so 1M hands get the same 150 tests as 200k)
evaluate = MaskableEvalCallback(eval_env, eval_freq=max(20_000, args.hands // 10) // GAMES, n_eval_episodes=500,
                                deterministic=False)  # sample cards, like in training

# Stop after --hands finished hands (after a restart: the hands left, from the moves done; a hand
# has 15.25 of our moves on average: 13 cards, plus 3 passes in 3 hands of 4). The move limit
# (16 per hand at most) is never reached first; it tells PPO how far along training is, for
# the falling learning rate (reset_num_timesteps=False: the limit counts the moves done too).
stop = StopTrainingOnMaxEpisodes(max_episodes=(args.hands - round(done / 15.25)) // GAMES, verbose=1)  # per game
model.learn(total_timesteps=16 * args.hands - done, reset_num_timesteps=False, callback=[save_copies, evaluate, stop])
model.save(f"{folder}/model")
print(f"saved to {folder}/model.zip")
