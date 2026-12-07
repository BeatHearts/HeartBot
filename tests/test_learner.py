"""Tests for train_b_together's pieces: the Learner (src/learner.py) and the pool of whole-B copies."""

import numpy as np
import pyspiel
import torch
from stable_baselines3.common.logger import configure

from src.envs.encoding import encode_big
from src.envs.hearts_env import HeartsEnv
from src.envs.selector_env import SelectorEnv
from src.evaluation import deal, play
from src.learner import Learner
from src.opponents.copy_pool import CopyPool
from src.opponents.random_bot import RandomBot
from src.ppo import make_ppo
from src.system_b import PASSERS, PLAYERS, SPECIALISTS, SystemBBot

GAME = pyspiel.load_game("hearts")


def tiny_learner(folder, env=None):
    model = make_ppo(env or HeartsEnv([None] * 3), seed=0, n_steps=64, net_size=16)
    model.set_logger(configure(str(folder), ["csv"]))
    return Learner(model)


def play_hand(bot, seed):
    """One hand with the bot in seat 0 and random bots in the others."""
    play(deal(GAME, seed), {0: bot, 1: RandomBot(1), 2: RandomBot(2), 3: RandomBot(3)})


def test_learner_buffer_and_update(tmp_path):
    learner = tiny_learner(tmp_path)
    model, buffer = learner.model, learner.model.rollout_buffer
    seen = {}  # the returns PPO trained on
    real_train = model.train
    model.train = lambda: (seen.update(returns=buffer.returns.copy()), real_train())

    play_hand(learner, 0)
    moves = len(learner.hand)
    assert moves in (13, 16)  # 13 cards, plus 3 passes in most hands
    learner.end_hand(-0.5)
    assert learner.hand == [] and buffer.pos == moves
    assert buffer.rewards[moves - 1, 0] == -0.5 and not buffer.rewards[:moves - 1].any()  # on the last move
    assert buffer.episode_starts[0, 0] == 1 and not buffer.episode_starts[1:moves].any()  # on the first

    ends = {moves - 1: -0.5}  # buffer position of each hand's last move -> that hand's reward
    total, seed = moves, 1
    while not seen:  # until the buffer (64 moves) is full and PPO updates
        play_hand(learner, seed)
        moves = len(learner.hand)
        if total + moves <= 64:
            ends[total + moves - 1] = -seed / 10
        learner.end_hand(-seed / 10)
        total, seed = total + moves, seed + 1
    for pos, reward in ends.items():
        assert np.isclose(seen["returns"][pos, 0], reward)  # a hand's last move: its return is the reward
    assert model._n_updates == model.n_epochs  # one real SB3 update
    obs = np.random.default_rng(0).random(model.observation_space.shape[0]).astype(np.float32)
    mask = np.ones(52, dtype=bool)
    sb3 = model.policy.get_distribution(torch.as_tensor(obs[None]), action_masks=mask[None]).distribution.probs[0]
    assert np.allclose(learner.player.probs(obs, mask), sb3.detach().numpy(), atol=1e-6)  # numpy follows the update
    assert buffer.pos == total - 64 and model.num_timesteps == total  # the rest starts the next round


def test_b_credits_each_move_to_its_part(tmp_path):
    selector = tiny_learner(tmp_path / "selector", SelectorEnv([None] * 3, [None] * len(SPECIALISTS)))
    specialists = [tiny_learner(tmp_path / name) for name in SPECIALISTS]
    b = SystemBBot(selector, specialists)
    for seed in range(8):
        play_hand(b, seed)
        passes = [len(specialists[p].hand) for p in PASSERS]
        assert sorted(passes) in ([0, 0], [0, 3])  # one passer makes all 3 passes (or no passing)
        assert sum(len(specialists[p].hand) for p in PLAYERS) == 13
        assert len(selector.hand) == 13 + (sum(passes) > 0)  # a choice per trick, plus one for passing
        for learner in [selector] + specialists:
            learner.end_hand(0.0)


def test_pool_of_folders(tmp_path):
    for hands in (0, 1300, 2600):
        (tmp_path / f"copy_{hands}_hands").mkdir()
    pool = CopyPool(str(tmp_path), load=lambda path: path, pattern="copy_*_hands")
    picks = pool.pick(np.random.default_rng(0))
    assert len(picks) == 3 and all(p.endswith("_hands") for p in picks)


def test_big_input_learners(tmp_path):
    selector = tiny_learner(tmp_path / "selector", SelectorEnv([None] * 3, [None] * 5, big=True))
    specialists = [tiny_learner(tmp_path / name, HeartsEnv([None] * 3, big=True)) for name in SPECIALISTS]
    b = SystemBBot(selector, specialists)
    assert b.encode is encode_big and specialists[0].encode is encode_big
    play_hand(b, 0)
    assert len(selector.hand) >= 13  # the selector chose at least once per move
