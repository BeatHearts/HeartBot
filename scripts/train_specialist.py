"""Train System B's specialists: steps 1-3 of B's training (before the rotation).

Run from the repo root, in this order, because each step uses the ones before it:
    .venv/bin/python -m scripts.train_specialist --name b1 --opponents selfplay --role normal_player
    .venv/bin/python -m scripts.train_specialist --name b1 --opponents selfplay --role moon_pair
    .venv/bin/python -m scripts.train_specialist --name b1 --opponents selfplay --role normal_passer
    .venv/bin/python -m scripts.train_specialist --name b1 --opponents selfplay --role moon_passer

--opponents mixed is version 2: in every hand, one normal opponent is swapped for a
rule bot. Use the same choice for every step of a run, the rotation included.

moon_pair trains the shooter and the blocker in turns, each against the other's newest copy.
--budget is A's number of training hands. Each specialist trains on its share (SHARE).
Each specialist is saved in runs/<name>/<specialist>/.

What to watch in tensorboard:
    rollout/ep_rew_mean should climb, because the opponents don't change while a
    specialist trains. In moon_pair the opponents change between turns, so the
    curve can drop when a new turn starts. The normal player trains by self-play,
    so for it watch eval/mean_reward instead (a test against random bots every 20,000 moves).
"""

import argparse
import os

from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from src.envs.hearts_env import HeartsEnv
from src.envs.rewards import moon_reward
from src.opponents.copy_bot import CopyBot
from src.opponents.copy_pool import CopyPool
from src.opponents.random_bot import RandomBot
from src.opponents.rule_bots import add_rule_bot
from src.opponents.two_phase_bot import TwoPhaseBot
from src.ppo import copy_player, make_ppo

# Share of A's training hands for each specialist before the rotation.
# The rotation gets the rest: normal player 10%, normal passer 4%, selector 20%.
SHARE = {"normal_player": 0.30, "shooter": 0.15, "blocker": 0.10,
         "normal_passer": 0.06, "moon_passer": 0.05}
TURNS = 4  # turns each for the shooter and the blocker

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--opponents", required=True, choices=["selfplay", "mixed"])
parser.add_argument("--role", required=True,
                    choices=["normal_player", "moon_pair", "normal_passer", "moon_passer"])
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--net", type=int, default=256)  # units in each of the 2 layers (src/ppo.py)
parser.add_argument("--budget", type=int, default=13_000)  # A's training hands
args = parser.parse_args()

run = f"runs/{args.name}"
random_passer = RandomBot(args.seed + 1)  # nobody can pass well until the passers are trained


def random_passing(player):
    """A bot that passes random cards and plays with the given bot.
    random_passing(None) as the env's helper: it passes for the bot being trained, which plays."""
    return TwoPhaseBot(random_passer, player)


def shuffle(bots, rng):
    """The bots in a random seat order (a new order every hand)."""
    return [bots[i] for i in rng.permutation(len(bots))]


def mix(bots, rng):
    """Version 2 (--opponents mixed): one of these bots is swapped for a rule bot."""
    return add_rule_bot(bots, rng) if args.opponents == "mixed" else bots


def is_passer(name):
    return name.endswith("passer")


def new_model(name, env):
    """A PPO model for one specialist, logged in runs/<name>/<specialist>/."""
    folder = f"{run}/{name}"
    if os.path.exists(folder):
        raise SystemExit(f"{folder} already exists: pick a new --name or delete it")
    # Passers make 3 moves per hand, so smaller rounds: every learner updates about every 150 hands
    model = make_ppo(env, args.seed, n_steps=512 if is_passer(name) else 2048, net_size=args.net)
    model.set_logger(configure(folder, ["stdout", "csv", "tensorboard"]))
    if name != "normal_player":
        copy_player(model, f"{run}/normal_player/model.zip")  # warm start
    return model


def train(model, name, hands, callbacks=()):
    """Train on about `hands` hands, in whole rounds.

    A specialist makes the same number of moves in every hand (13 plays or 3 passes),
    so we can give SB3 a number of moves. It always finishes its last round."""
    moves = hands * (3 if is_passer(name) else 13)
    rounds = max(1, round(moves / model.n_steps))
    print(f"{name}: about {hands} hands = {rounds} rounds")
    model.learn(total_timesteps=rounds * model.n_steps, callback=list(callbacks),
                reset_num_timesteps=False)


if args.role == "normal_player":
    copies = f"{run}/normal_player/copies"
    pool = CopyPool(copies)  # self-play: saved copies of itself

    def opponents(rng):
        return mix([random_passing(copy) for copy in pool.pick(rng)], rng)

    model = new_model("normal_player", HeartsEnv(opponents, helper=random_passing(None)))
    model.save(f"{copies}/copy_0_steps")  # the untrained bot is the first copy
    save_copies = CheckpointCallback(save_freq=20_000, save_path=copies, name_prefix="copy")
    # The fixed yardstick, the same as A's
    eval_env = Monitor(HeartsEnv([RandomBot(1000 + i) for i in range(3)],
                                 helper=TwoPhaseBot(RandomBot(999), None)))
    eval_env.reset(seed=1000)  # the same test deals in every run
    evaluate = MaskableEvalCallback(eval_env, eval_freq=20_000, n_eval_episodes=500,
                                    deterministic=False)
    train(model, "normal_player", round(SHARE["normal_player"] * args.budget), [save_copies, evaluate])
    model.save(f"{run}/normal_player/model")

elif args.role == "moon_pair":
    normal = random_passing(CopyBot(f"{run}/normal_player/model.zip"))
    newest = {}  # the newest frozen copy of the shooter and of the blocker

    def save_copy(name, model, turn):
        path = f"{run}/{name}/copies/turn_{turn}.zip"
        model.save(path)
        newest[name] = random_passing(CopyBot(path))

    def shooter_opponents(rng):  # a rule bot only ever replaces a normal player
        return shuffle([newest["blocker"]] + mix([normal, normal], rng), rng)

    def blocker_opponents(rng):
        return shuffle([newest["shooter"]] + mix([normal, normal], rng), rng)

    shooter = new_model("shooter", HeartsEnv(shooter_opponents, reward=moon_reward,
                                             helper=random_passing(None)))
    blocker = new_model("blocker", HeartsEnv(blocker_opponents, helper=random_passing(None)))
    save_copy("blocker", blocker, 0)  # before any training, it plays like the normal player

    for turn in range(1, TURNS + 1):
        print(f"turn {turn} of {TURNS}")
        for name, model in [("shooter", shooter), ("blocker", blocker)]:
            train(model, name, round(SHARE[name] * args.budget / TURNS))
            save_copy(name, model, turn)
    shooter.save(f"{run}/shooter/model")
    blocker.save(f"{run}/blocker/model")

else:  # the passers: after passing, a frozen player finishes our hand
    # The opponents pass randomly here too. We might switch them to the trained passers later.
    normal_player = CopyBot(f"{run}/normal_player/model.zip")
    normal = random_passing(normal_player)
    if args.role == "normal_passer":
        env = HeartsEnv(lambda rng: mix([normal] * 3, rng), helper=TwoPhaseBot(None, normal_player))
    else:  # the moon passer: 1 blocker and 2 normal players, and the shooter finishes its hand
        blocker = random_passing(CopyBot(f"{run}/blocker/model.zip"))
        env = HeartsEnv(lambda rng: shuffle([blocker] + mix([normal, normal], rng), rng), reward=moon_reward,
                        helper=TwoPhaseBot(None, CopyBot(f"{run}/shooter/model.zip")))
    model = new_model(args.role, env)
    train(model, args.role, round(SHARE[args.role] * args.budget))
    model.save(f"{run}/{args.role}/model")

print(f"saved in {run}/")
