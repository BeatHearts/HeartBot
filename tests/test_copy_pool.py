import numpy as np
from sb3_contrib import MaskablePPO

from src.envs.hearts_env import HeartsEnv
from src.opponents.copy_pool import CopyPool
from src.opponents.random_bot import RandomBot


def save_copies(folder, all_steps):
    model = MaskablePPO("MlpPolicy", HeartsEnv([RandomBot(i) for i in range(3)]), seed=0)
    for steps in all_steps:
        model.save(f"{folder}/copy_{steps}_steps")


def test_picks_newest_copies(tmp_path):
    # 12 copies: only the 10 newest can be picked, the newest about 55% of the time
    save_copies(tmp_path, range(0, 240_000, 20_000))
    pool = CopyPool(str(tmp_path))
    rng = np.random.default_rng(0)
    picks = [bot for _ in range(300) for bot in pool.pick(rng)]

    files = {id(bot): f for f, bot in pool.loaded.items()}
    picked = [files[id(bot)] for bot in picks]  # fails if an old copy was picked
    assert len(pool.loaded) == 10
    newest = sum(f.endswith("copy_220000_steps.zip") for f in picked) / len(picked)
    assert 0.45 < newest < 0.65


def test_load_option(tmp_path):
    # the pool loads each copy with the function it's given (e.g. load_selector)
    for steps in (0, 20_000):
        (tmp_path / f"copy_{steps}_steps.zip").touch()
    pool = CopyPool(str(tmp_path), load=lambda f: "loaded " + f)
    picks = pool.pick(np.random.default_rng(0))
    assert len(picks) == 3 and all(p.startswith("loaded ") for p in picks)


def test_env_plays_against_copies(tmp_path):
    save_copies(tmp_path, [0])
    env = HeartsEnv(CopyPool(str(tmp_path)).pick)
    rng = np.random.default_rng(0)
    for seed in range(10):
        env.reset(seed=seed)
        done = False
        while not done:
            _, _, done, _, _ = env.step(rng.choice(np.flatnonzero(env.action_masks())))
