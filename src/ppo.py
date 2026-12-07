"""The PPO settings, shared by System A and every part of System B.

Compared with our first settings (SB3's defaults, 4 epochs, rounds of 2,048 moves), these were
never worse in our tests, better with greedy play, and their PPO update is about 6x faster."""

from sb3_contrib import MaskablePPO
from stable_baselines3.common.utils import LinearSchedule


def make_ppo(env, seed, n_steps=16_384, net_size=256):
    return MaskablePPO(
        "MlpPolicy",
        env,
        gamma=1.0,  # no discount: every move is judged by the final score
        n_steps=n_steps,  # moves per round: 16,384 is about 1,000 hands for A
        batch_size=2048,  # moves per gradient step
        n_epochs=3,  # each round is read 3 times
        ent_coef=0.01,  # entropy bonus: keeps some variety in the moves
        gae_lambda=1.0,  # each move is judged by the hand's real final score
        target_kl=0.03,  # a round's epochs stop early if the bot changes too much
        learning_rate=LinearSchedule(3e-4, 3e-5, 1.0),  # falls over training (the scripts tell PPO how far along it is)
        policy_kwargs=dict(net_arch=dict(pi=[net_size] * 2, vf=[net_size] * 2)),  # player and guesser: 2 layers each
        seed=seed,
        verbose=1,
    )


def copy_player(model, path):
    """Warm start: copy the player network from a saved bot. The guesser stays fresh,
    because it guesses the reward, and some roles have a different reward."""
    start = MaskablePPO.load(path, device="cpu", seed=None).policy  # seed=None: see CopyBot
    model.policy.mlp_extractor.policy_net.load_state_dict(start.mlp_extractor.policy_net.state_dict())
    model.policy.action_net.load_state_dict(start.action_net.state_dict())
