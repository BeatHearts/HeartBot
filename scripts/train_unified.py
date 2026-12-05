"""Test run: train System A (one PPO bot) against 3 random bots.

Run from the repo root:
    .venv/bin/python -m scripts.train_unified

Watch rollout/ep_rew_mean (average reward over the last 100 hands).
Random play gets about -0.25 (6.5 points / 26); it should climb above that.

To see the curves, run this in a second terminal and open http://localhost:6006
    .venv/bin/tensorboard --logdir runs/tensorboard
"""

from sb3_contrib import MaskablePPO

from src.envs.hearts_env import HeartsEnv
from src.opponents.random_bot import RandomBot

STEPS = 200_000  # our bot's moves, about 13,000 hands
SEED = 0

env = HeartsEnv([RandomBot(SEED + i) for i in (1, 2, 3)])

# Everything not set here stays at the library defaults
model = MaskablePPO(
    "MlpPolicy",
    env,
    gamma=1.0,  # no discount: every move is judged by the final score
    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),  # player and guesser
    seed=SEED,
    verbose=1,
    tensorboard_log="runs/tensorboard",
)
model.learn(total_timesteps=STEPS, tb_log_name="unified_test")
model.save("runs/unified_test")
print("saved to runs/unified_test.zip")
