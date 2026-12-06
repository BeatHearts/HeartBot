import torch

from src.envs.hearts_env import HeartsEnv
from src.opponents.random_bot import RandomBot
from src.ppo import copy_player, make_ppo


def test_copy_player(tmp_path):
    # after the warm start, the new bot picks cards exactly like the saved one,
    # but its guesser is still its own
    env = HeartsEnv([RandomBot(i) for i in (1, 2, 3)])
    saved = make_ppo(env, seed=0)
    saved.save(str(tmp_path / "saved"))
    new = make_ppo(env, seed=1)  # different starting weights
    copy_player(new, str(tmp_path / "saved.zip"))

    obs, _ = env.reset(seed=0)
    obs = torch.as_tensor(obs).unsqueeze(0)
    chances = [bot.policy.get_distribution(obs).distribution.probs for bot in (new, saved)]
    guesses = [bot.policy.predict_values(obs) for bot in (new, saved)]
    assert torch.allclose(*chances)
    assert not torch.allclose(*guesses)
