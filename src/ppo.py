"""The PPO settings, shared by System A and every part of System B."""

from sb3_contrib import MaskablePPO


def make_ppo(env, seed, n_steps=2048, net_size=256):
    return MaskablePPO(
        "MlpPolicy",
        env,
        gamma=1.0,  # no discount: every move is judged by the final score
        n_epochs=4,  # read each round 4 times, not the default 10, which changed the bot too much
        n_steps=n_steps,  # moves per round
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
