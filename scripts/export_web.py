"""Exports trained bots to the website (website/bots), so the browser can play them.

Run everything from the repo root. Running the script with no options prints this help.

Add a bot, or replace the bot that has the same id (it keeps its place in the list):
    .venv/bin/python -m scripts.export_web --run orcd/a_v2_s1 --id system-a --name "Soloist (System A)" \\
        --description "One neural network that passes and plays every card."
  --run: a folder under runs/. A System B run (it has a selector/ folder) exports its
         selector and its 5 specialists; any other run exports runs/<run>/model.zip (System A).
  --id: lowercase letters, digits and dashes. It is also the bot's folder in website/bots.
  --name: the name players see. --description: one line about the bot, in plain words.
  --dtype float32: exact weights, but twice the size of the default float16.

Remove a bot (its entry in the manifest and its folder):
    .venv/bin/python -m scripts.export_web --remove system-a

List the bots on the site:
    .venv/bin/python -m scripts.export_web --list

After adding, replacing or removing bots, remake the test vectors and run the tests.
They check that the browser bots play like the Python bots:
    .venv/bin/python -m scripts.export_web --vectors
    node --test tests/web/
  --vectors plays seeded hands with every bot of the manifest in Python (OpenSpiel and the
  repo's bots) and saves what the JavaScript must reproduce in tests/web/vectors/neural.json.

What gets written:
  website/bots/<id>/<net>.bin: one file per network (policy.bin for System A; selector.bin and
    one file per specialist for System B). Little-endian numbers: W1 (inputs x outputs, row by
    row), b1, W2, b2, W3, b3, all float16 or all float32.
  website/bots/manifest.json: {"version": 1, "bots": [...]}, read by website/js/bots/registry.js.
    Each bot: id, name, kind ("A" or "B"), run, description, input (595 or 1040), dtype,
    nets {net: {file, layers}} and stats (hands_trained for the ORCD batches, and points per
    hand against 3 xinxin bots from runs/eval/points, greedy and sampled, when they exist).
--out DIR uses another folder instead of website/bots (for experiments).
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from scripts.web_vectors import new_hand, random_hands
from src.envs.encoding import BIG_SIZE, ENCODING_SIZE, is_passing
from src.opponents.copy_bot import CopyBot, FastPolicy
from src.opponents.rule_bots import CautiousBot, LowBot, ShooterBot
from src.opponents.test_rule_bots import OpportunistBot
from src.system_b import SPECIALISTS, SystemBBot

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
POINTS = RUNS / "eval" / "points"
SITE_BOTS = ROOT / "website" / "bots"
VECTORS = ROOT / "tests" / "web" / "vectors" / "neural.json"

RULE_IDS = {"cautious", "shooter", "low", "opportunist", "random"}  # the site's built-in bots
HANDS_TRAINED = {"orcd": 3_000_000, "orcd_1m": 1_000_000}  # by the run's top folder
DTYPES = {"float16": "<f2", "float32": "<f4"}  # little-endian
CARD_INPUTS = {ENCODING_SIZE, BIG_SIZE}  # 595 or 1,040 numbers
SELECTOR_INPUTS = {size + len(SPECIALISTS) for size in CARD_INPUTS}  # plus its last choice


# ---- Exporting ----

def nets_of(run):
    """The bot's kind ("A" or "B") and its networks: {name: path of model.zip}."""
    folder = RUNS / run
    if not folder.is_dir():
        raise SystemExit(f"no folder runs/{run}")
    if (folder / "selector").is_dir():  # System B: a selector and 5 specialists
        kind, paths = "B", {name: folder / name / "model.zip" for name in ["selector"] + SPECIALISTS}
    else:
        kind, paths = "A", {"policy": folder / "model.zip"}
    missing = [str(path.relative_to(ROOT)) for path in paths.values() if not path.exists()]
    if missing:
        raise SystemExit(f"missing {', '.join(missing)}")
    return kind, paths


def load_layers(path, selector):
    """A saved network's (weight (inputs x outputs), bias) pairs, exactly as the Python bots use them."""
    model = MaskablePPO.load(path, device="cpu", seed=None)
    policy = model.policy
    kinds = [type(layer) for layer in policy.mlp_extractor.policy_net]
    if (kinds != [torch.nn.Linear, torch.nn.Tanh, torch.nn.Linear, torch.nn.Tanh]
            or not isinstance(policy.action_net, torch.nn.Linear)
            or type(policy.features_extractor).__name__ != "FlattenExtractor"):
        raise SystemExit(f"{path}: expected an MlpPolicy with Linear, Tanh, Linear, Tanh, then Linear")
    layers = FastPolicy(model).layers  # float32 copies, (inputs x outputs) weights
    inputs, outputs = layers[0][0].shape[0], layers[-1][1].shape[0]
    wanted_inputs, wanted_outputs = (SELECTOR_INPUTS, len(SPECIALISTS)) if selector else (CARD_INPUTS, 52)
    if inputs not in wanted_inputs or outputs != wanted_outputs:
        raise SystemExit(f"{path}: {inputs} inputs and {outputs} outputs, expected "
                         f"{' or '.join(map(str, sorted(wanted_inputs)))} inputs and {wanted_outputs} outputs")
    return layers


def net_bytes(layers, dtype):
    """W1, b1, W2, b2, W3, b3 as little-endian numbers, each weight matrix row by row."""
    if dtype == "float16":
        biggest = max(float(np.abs(a).max()) for layer in layers for a in layer)
        if biggest > 65504:  # the largest float16
            raise SystemExit(f"a weight of {biggest} does not fit in float16: use --dtype float32")
    return b"".join(np.ascontiguousarray(a, dtype=DTYPES[dtype]).tobytes() for layer in layers for a in layer)


def stats_of(run):
    """Hands trained (known for the ORCD batches) and points per hand against 3 xinxin bots,
    from scripts/evaluate.py's saved results (lower is better)."""
    stats = {}
    top = run.split("/")[0]
    if top in HANDS_TRAINED:
        stats["hands_trained"] = HANDS_TRAINED[top]
    tag = run.replace("/", "-")
    for key, name in (("vs_xinxin_greedy", f"{tag}-greedy_against_xinxin50_1000.npy"),
                      ("vs_xinxin_sampled", f"{tag}_against_xinxin50_1000.npy")):
        if (POINTS / name).exists():
            stats[key] = round(float(np.load(POINTS / name).mean()), 3)
    return stats


def read_manifest(out):
    path = out / "manifest.json"
    if not path.exists():
        return {"version": 1, "bots": []}
    return json.loads(path.read_text(encoding="utf-8"))


def write_manifest(out, manifest):
    text = json.dumps(manifest, indent=2, ensure_ascii=False)
    # lists of numbers (layer sizes) on one line each
    text = re.sub(r"\[\s*((?:\d+,\s*)*\d+)\s*\]", lambda m: "[" + ", ".join(re.split(r",\s*", m.group(1))) + "]", text)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(text + "\n", encoding="utf-8")


def ignored_by_git(path):
    """True if the repo's .gitignore would keep this file out of git (so the site would miss it)."""
    try:
        return subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=ROOT).returncode == 0
    except OSError:  # no git: nothing to check
        return False


def check_id(bot_id):
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", bot_id):
        raise SystemExit(f"bad id {bot_id!r}: use lowercase letters, digits and single dashes, e.g. system-a")
    if bot_id in RULE_IDS:
        raise SystemExit(f"{bot_id!r} is a built-in rule bot's id")


def export(run, bot_id, name, description, dtype, out):
    check_id(bot_id)
    kind, paths = nets_of(run)
    folder = out / bot_id
    if out == SITE_BOTS and any(ignored_by_git(folder / f"{net}.bin") for net in paths):
        raise SystemExit(f"git would ignore {folder.relative_to(ROOT)} (see .gitignore): choose another id")
    nets = {net: load_layers(path, net == "selector") for net, path in paths.items()}

    if folder.exists():
        shutil.rmtree(folder)  # replacing a bot: drop its old files
    folder.mkdir(parents=True)
    entry_nets = {}
    for net, layers in nets.items():
        data = net_bytes(layers, dtype)
        (folder / f"{net}.bin").write_bytes(data)
        sizes = [layers[0][0].shape[0]] + [b.shape[0] for _, b in layers]
        entry_nets[net] = {"file": f"{bot_id}/{net}.bin", "layers": sizes}
        print(f"wrote {folder / f'{net}.bin'}: layers {sizes}, {len(data):,} bytes")

    card_net = "policy" if kind == "A" else "normal_passer"
    entry = {"id": bot_id, "name": name, "kind": kind, "run": run, "description": description,
             "input": entry_nets[card_net]["layers"][0], "dtype": dtype, "nets": entry_nets,
             "stats": stats_of(run)}
    manifest = read_manifest(out)
    ids = [bot["id"] for bot in manifest["bots"]]
    if bot_id in ids:
        manifest["bots"][ids.index(bot_id)] = entry  # same place in the list
    else:
        manifest["bots"].append(entry)
    write_manifest(out, manifest)
    print(f"{'replaced' if bot_id in ids else 'added'} {bot_id} ({kind}, {run}) in {out / 'manifest.json'}")
    print("now remake the test vectors: .venv/bin/python -m scripts.export_web --vectors")


def remove(bot_id, out):
    manifest = read_manifest(out)
    if bot_id not in [bot["id"] for bot in manifest["bots"]]:
        raise SystemExit(f"no bot {bot_id!r} in {out / 'manifest.json'}")
    manifest["bots"] = [bot for bot in manifest["bots"] if bot["id"] != bot_id]
    write_manifest(out, manifest)
    if (out / bot_id).exists():
        shutil.rmtree(out / bot_id)
    print(f"removed {bot_id}; now remake the test vectors: .venv/bin/python -m scripts.export_web --vectors")


def list_bots(out):
    bots = read_manifest(out)["bots"]
    if not bots:
        print(f"no trained bots in {out / 'manifest.json'}")
    for bot in bots:
        size = sum((out / net["file"]).stat().st_size for net in bot["nets"].values() if (out / net["file"]).exists())
        print(f"{bot['id']}: {bot['name']} (System {bot['kind']}, run {bot['run']}, {bot['dtype']}, "
              f"{size / 1e6:.2f} MB) {bot['stats']}")


# ---- Test vectors for tests/web/neural.test.mjs ----

def record(policy, tag, calls):
    """Wraps a FastPolicy so each of its chance calculations is saved in calls as (tag, chances)."""
    def recorded(obs, action_masks):
        p = FastPolicy.probs(policy, obs, action_masks)
        calls.append((tag, p.copy()))
        return p
    policy.probs = recorded


RULE_NAMES = ["low", "cautious", "shooter", "opportunist", "random"]


def rule_policy(name, rng):
    """A rule bot's move function (a new bot for each hand and seat, like the Opportunist needs)."""
    if name == "random":
        return lambda state: int(rng.choice(state.legal_actions()))
    return {"low": LowBot, "cautious": CautiousBot, "shooter": ShooterBot, "opportunist": OpportunistBot}[name]().pick


def short(p):
    return round(float(p), 8)


def other_specialists(bot, state, seat, legal, used):
    """What every other specialist allowed now would have computed (as CopyBot.pick does), so
    every specialist network gets checked, even one the selector rarely picks."""
    mask = np.zeros(52, dtype=bool)
    mask[legal] = True
    out = []
    for k in [0, 1] if is_passing(state) else [2, 3, 4]:
        if k != used:
            specialist = bot.specialists[k]
            probs = FastPolicy.probs(specialist.fast, specialist.encode(state, seat), mask)  # not recorded
            out.append({"k": k, "probs": [short(probs[c]) for c in legal], "greedy": int(np.argmax(probs))})
    return out


VECTORS_FORMAT = (
    "One record per hand. 'table' says who sits where: the bot (one bot object for all its seats and "
    "hands, like one SystemBBot in Python) and seeded rule bots. 'greedy': the bot played its most likely "
    "choices (else it sampled them, like in training). Replay 'actions' from passDir and the dealt "
    "'hands'. At each of the bot's moves, 'decisions' has: i (the move's index in actions), seat, probs "
    "(Python's chances, with float32 weights, for the legal cards in ascending order, rounded to 8 "
    "decimals) and greedy (the most likely card). System B also has: sel (the selector's 5 chances, 0 for "
    "choices not allowed now) and selGreedy (its most likely choice), both null when passes 2 and 3 reuse "
    "the passer of pass 1; use (the specialist that picked the card, by index in normal_passer, "
    "moon_passer, normal_player, shooter, blocker; it is also the selector's memory afterwards, and in "
    "sampled hands it may differ from selGreedy); probs and greedy are that specialist's; alt (the other "
    "specialists allowed now: [{k, probs, greedy}], what each would have computed).")


def bot_hands(entry, count):
    """Plays count seeded hands with the bot in Python and records its decisions."""
    run = RUNS / entry["run"]
    calls = []  # (tag, chances) of every network call during one pick
    if entry["kind"] == "A":
        bot = CopyBot(str(run / "model.zip"))
        record(bot.fast, "card", calls)
        card_bots = [bot]
    else:
        bot = SystemBBot.from_run(str(run))
        record(bot.selector, "selector", calls)
        for k, specialist in enumerate(bot.specialists):
            record(specialist.fast, k, calls)
        card_bots = bot.specialists
    seed = zlib.crc32(entry["id"].encode())  # the same hands for the same id, whatever other bots exist
    rng = np.random.default_rng(seed)  # deals, rule bots and their random moves
    np.random.seed(seed)  # the trained bots sample with numpy's global random numbers

    hands = []
    for h in range(count):
        # every pass direction, greedy and sampled, and the bot in 1 or 2 seats, in turn
        pass_dir, greedy, seats = h % 4, (h // 4) % 2 == 0, [0, 2] if (h // 8) % 2 else [0]
        bot.greedy = greedy
        for card_bot in card_bots:
            card_bot.greedy = greedy
        dealt = random_hands(rng)
        table = [entry["id"] if seat in seats else RULE_NAMES[rng.integers(len(RULE_NAMES))] for seat in range(4)]
        others = {seat: rule_policy(table[seat], rng) for seat in range(4) if seat not in seats}
        state = new_hand(pass_dir, dealt)
        actions, decisions = [], []
        while not state.is_terminal():
            seat, legal = state.current_player(), state.legal_actions()
            if seat not in seats:
                action = int(others[seat](state))
            else:
                calls.clear()
                action = int(bot.pick(state))
                *selector, (tag, probs) = calls  # the selector's call (if any), then the card network's
                greedy_card = int(np.argmax(probs))
                assert greedy_card in legal and probs[action] > 0 and (action == greedy_card or not greedy)
                decision = {"i": len(actions), "seat": seat, "probs": [short(probs[c]) for c in legal],
                            "greedy": greedy_card}
                if entry["kind"] == "B":
                    assert tag == bot.last[seat] and len(selector) <= 1
                    sel = selector[0][1] if selector else None
                    decision["sel"] = None if sel is None else [short(p) for p in sel]
                    decision["selGreedy"] = None if sel is None else int(np.argmax(sel))
                    decision["use"] = tag
                    decision["alt"] = other_specialists(bot, state, seat, legal, tag)
                decisions.append(decision)
            actions.append(action)
            state.apply_action(action)
        hands.append({"bot": entry["id"], "passDir": pass_dir, "greedy": greedy, "table": table,
                      "hands": dealt, "actions": actions, "decisions": decisions})
    return hands


def make_vectors(out, count):
    bots = read_manifest(out)["bots"]
    if not bots:
        raise SystemExit(f"no bots in {out / 'manifest.json'}")
    summary, hands = [], []
    for entry in bots:
        played = bot_hands(entry, count)
        decisions = sum(len(hand["decisions"]) for hand in played)
        summary.append({"id": entry["id"], "kind": entry["kind"], "run": entry["run"], "hands": count,
                        "decisions": decisions})
        hands += played
        print(f"{entry['id']}: {count} hands, {decisions} decisions")
    note = "Made by scripts/export_web.py --vectors from OpenSpiel and the repo's Python bots. Do not edit."
    lines = [json.dumps(hand, separators=(",", ":")) for hand in hands]
    text = (f'{{\n"note":{json.dumps(note)},\n"format":{json.dumps(VECTORS_FORMAT)},\n'
            f'"bots":{json.dumps(summary)},\n"hands":[\n' + ",\n".join(lines) + "\n]}\n")
    VECTORS.parent.mkdir(parents=True, exist_ok=True)
    VECTORS.write_text(text, encoding="utf-8")
    print(f"wrote {VECTORS}: {VECTORS.stat().st_size / 1e6:.2f} MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run", help="a run folder under runs/, e.g. orcd/a_v2_s1")
    action.add_argument("--remove", metavar="ID", help="remove this bot")
    action.add_argument("--list", action="store_true", help="list the bots")
    action.add_argument("--vectors", action="store_true", help="remake tests/web/vectors/neural.json")
    parser.add_argument("--id", help="the bot's id, e.g. system-a")
    parser.add_argument("--name", help='the name players see, e.g. "Soloist (System A)"')
    parser.add_argument("--description", default="", help="one line about the bot, in plain words")
    parser.add_argument("--dtype", choices=list(DTYPES), default="float16")
    parser.add_argument("--hands", type=int, default=128, help="--vectors: hands per bot (at least 40)")
    parser.add_argument("--out", type=Path, default=SITE_BOTS, help="folder of manifest.json (default website/bots)")
    if len(sys.argv) == 1:
        parser.print_help()
        return
    args = parser.parse_args()
    out = args.out.resolve()
    if args.run:
        if not args.id or not args.name:
            parser.error("--run needs --id and --name")
        run = args.run.removeprefix("runs/").strip("/")
        export(run, args.id, args.name, args.description, args.dtype, out)
    elif args.remove:
        remove(args.remove, out)
    elif args.list:
        list_bots(out)
    elif args.vectors:
        if args.hands < 40:
            parser.error("--hands must be at least 40")
        make_vectors(out, args.hands)
    else:
        parser.error("choose one of --run, --remove, --list or --vectors")


if __name__ == "__main__":
    main()
