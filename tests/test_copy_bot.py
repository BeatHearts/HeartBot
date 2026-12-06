import numpy as np
import pyspiel
import torch
from sb3_contrib import MaskablePPO

from src.envs.hearts_env import HeartsEnv
from src.opponents.copy_bot import CopyBot
from src.opponents.random_bot import RandomBot


def make_copy_bot(tmp_path):
    # save an untrained bot, then load it as an opponent
    env = HeartsEnv([RandomBot(i) for i in range(3)])
    path = str(tmp_path / "model")
    MaskablePPO("MlpPolicy", env, seed=0).save(path)
    return CopyBot(path)


def test_plays_legal_cards(tmp_path):
    # one CopyBot plays all 4 seats for 20 full hands
    bot = make_copy_bot(tmp_path)
    game = pyspiel.load_game("hearts")
    rng = np.random.default_rng(0)
    for _ in range(20):
        state = game.new_initial_state()
        while not state.is_terminal():
            if state.is_chance_node():
                actions, probs = zip(*state.chance_outcomes())
                state.apply_action(int(rng.choice(actions, p=probs)))
            else:
                card = bot.pick(state)
                assert card in state.legal_actions()
                state.apply_action(card)


def test_samples_cards(tmp_path):
    # same position, asked 50 times: sampling should not always give the same card
    bot = make_copy_bot(tmp_path)
    state = pyspiel.load_game("hearts").new_initial_state()
    state.apply_action(1)  # pass left, so the next step deals the cards
    while state.is_chance_node():
        state.apply_action(state.legal_actions()[0])
    picks = {bot.pick(state) for _ in range(50)}
    assert len(picks) > 1


def test_loading_keeps_random_numbers(tmp_path):
    # if loading reset the random numbers, the number after it would always be the same
    make_copy_bot(tmp_path)

    def after_load(before):
        torch.manual_seed(before)
        CopyBot(str(tmp_path / "model"))
        return torch.rand(1).item()

    assert after_load(1) != after_load(2)
