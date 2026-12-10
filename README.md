# HeartBot

Reinforcement learning bots for the card game Hearts. A class project for MIT 6.7920 (Reinforcement Learning) by [S M A Nahian](https://smanahian.com) and [Nujhat Ahmed Disha](https://www.linkedin.com/in/ndisha/).

Play against the bots in your browser: **[beathearts.github.io](https://beathearts.github.io)**

## The two designs

- **System A** (Soloist on the site): one neural network that passes and plays every card.
- **System B** (Ensemble): five specialist networks, two for passing and three for playing, plus a selector network that picks which specialist makes each move. Adapted from [Demirdöver, Baykal and Alpaslan (2022)](https://doi.org/10.55730/1300-0632.3940).

Both learn by self-play with PPO on OpenSpiel's Hearts. Against xinxin, System A took 0.4 to 1.0 fewer points per hand than System B in every setting we tested (p < 0.05).

## Layout

| Folder | What's in it |
|---|---|
| `src/` | The Hearts environment, input encoding, rewards, PPO settings, System B, and the opponents (rule bots, saved copies, xinxin) |
| `scripts/` | Training, evaluation and export to the website. Each script's docstring shows how to run it. |
| `tests/` | Python tests. `tests/web/` checks the website's JavaScript against the Python code. |
| `website/` | The browser game: plain JavaScript, no build step |

## Setup

Python 3.11:

```sh
python3.11 -m venv .venv
.venv/bin/pip install open_spiel==2.0.2 stable-baselines3==2.9.2 sb3-contrib==2.9.2 torch numpy gymnasium pytest
```

Testing against xinxin needs OpenSpiel built from source with `OPEN_SPIEL_BUILD_WITH_XINXIN=ON`. The scripts expect that build's Python at `../open_spiel_xinxin/venv/bin/python`.

## Train, evaluate, test

These train the bots on the website: 3M hands each, a rule bot among the opponents in every hand, 1,040 input numbers. Runs are saved to `runs/` (not in git).

```sh
.venv/bin/python -m scripts.train_unified --name a_v2_s1 --opponents mixed --big-input --hands 3000000 --seed 1
.venv/bin/python -m scripts.train_b_together --name b_v2_s1 --opponents mixed --big-input --budget 3000000 --seed 1
../open_spiel_xinxin/venv/bin/python -m scripts.evaluate --bots a_v2_s1 b_v2_s1 --opponents xinxin --greedy
.venv/bin/python -m pytest tests
node --test tests/web/
```

## Website

`scripts/export_web.py` exports trained bots to `website/bots/` (run it with no options for help). To try the site locally, serve `website/` with any static file server, for example `npx serve website`. Pushes to the `website` branch publish it ([workflow](.github/workflows/website.yml)).

## Credits

[OpenSpiel](https://github.com/google-deepmind/open_spiel) for the Hearts game, [sb3-contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib) for PPO with illegal moves masked, PPO itself from [Schulman et al. (2017)](https://arxiv.org/abs/1707.06347), and [xinxin](https://github.com/nathansttt/hearts), Nathan Sturtevant's Hearts program, which we test against.
