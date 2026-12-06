"""Picks the 3 opponents for each hand from the saved copies of our bot (self-play).

Each opponent is the newest copy half the time, otherwise a random one of the
10 newest copies. Give HeartsEnv the pick function: HeartsEnv(CopyPool(folder).pick)

By default each copy is loaded as a CopyBot (a card-playing bot). For System B's
selector copies, give load=load_selector (src/system_b.py).
"""

import glob
import os

from src.opponents.copy_bot import CopyBot

RECENT = 10  # how many of the newest copies can be picked
NEWEST_SHARE = 0.5  # how often an opponent is the newest copy


def steps(path):
    # "runs/x/copies/copy_20000_steps.zip" -> 20000
    return int(os.path.basename(path).split("_")[1])


class CopyPool:
    def __init__(self, folder, load=CopyBot):
        self.folder = folder  # where the training script saves the copies
        self.load = load  # how to load one copy from its file
        self.loaded = {}  # file -> loaded copy, so each copy is loaded only once

    def pick(self, rng):
        files = sorted(glob.glob(f"{self.folder}/copy_*_steps.zip"), key=steps)
        recent = files[-RECENT:]
        if not recent:
            raise FileNotFoundError(f"no copies in {self.folder}")
        # load new copies, and forget old ones that can't be picked anymore
        self.loaded = {f: self.loaded[f] if f in self.loaded else self.load(f) for f in recent}

        opponents = []
        for _ in range(3):
            if rng.random() < NEWEST_SHARE:
                opponents.append(self.loaded[recent[-1]])
            else:
                opponents.append(self.loaded[recent[rng.integers(len(recent))]])
        return opponents
