"""FastPolicy must make exactly the choices MaskablePPO would (it's only faster)."""

import numpy as np
import torch

from src.envs.hearts_env import HeartsEnv
from src.envs.selector_env import SelectorEnv
from src.opponents.copy_bot import FastPolicy
from src.ppo import make_ppo


def test_same_chances_and_greedy_choice_as_sb3():
    rng = np.random.default_rng(0)
    for env in [HeartsEnv([None] * 3), HeartsEnv([None] * 3, big=True), SelectorEnv([None] * 3, [None] * 5)]:
        model = make_ppo(env, seed=0, net_size=32)
        fast = FastPolicy(model)
        size, choices = env.observation_space.shape[0], env.action_space.n
        for _ in range(20):
            obs = rng.random(size).astype(np.float32)
            mask = rng.random(choices) < 0.5
            mask[rng.integers(choices)] = True  # at least one legal choice
            sb3 = model.policy.get_distribution(torch.as_tensor(obs)[None], action_masks=mask[None])
            assert np.allclose(fast.probs(obs, mask).numpy(), sb3.distribution.probs[0].detach().numpy(), atol=1e-6)
            greedy, _ = model.predict(obs, action_masks=mask, deterministic=True)
            assert fast.predict(obs, mask, deterministic=True)[0] == int(greedy)
            assert mask[fast.predict(obs, mask)[0]]  # a sampled choice is always legal
