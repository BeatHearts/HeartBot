"""Test vectors for the website's JavaScript game core (tests/web).

Plays hands of Hearts in OpenSpiel with fixed seeds and saves what the JavaScript must
reproduce exactly. The repo's Python code is the ground truth:
  engine.json: every legal-move list, hearts-broken flag, points taken and final points.
  encode.json: the 595 (small) and 1,040 (big) input numbers of src/envs/encoding.py.
  rules.json: the picks of the rule bots in src/opponents (Low, Cautious, Shooter, Opportunist).

Run from the repo root: .venv/bin/python -m scripts.web_vectors
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyspiel

from src.envs.encoding import BIG_SIZE, DEAL_DONE, ENCODING_SIZE, PASS_DONE, encode, encode_big, is_penalty
from src.envs.scoring import final_penalties
from src.opponents.rule_bots import CautiousBot, LowBot, ShooterBot, current_trick, danger, rank, suit
from src.opponents.test_rule_bots import TAKEN, OpportunistBot

OUT = Path(__file__).resolve().parent.parent / "tests" / "web" / "vectors"
GAME = pyspiel.load_game("hearts")

CLUBS, HEARTS = 0, 2
ACE_CLUBS, QUEEN_SPADES = 48, 43
ALL_HEARTS = list(range(HEARTS, 52, 4))
PLAIN = [card for card in range(52) if card % 4 in (1, 3) and card != QUEEN_SPADES]  # diamonds and spades, no Q♠
PASS_NAMES = ["no pass", "pass left", "pass across", "pass right"]
HAND_SLICE = slice(160, 212)  # current hand in OpenSpiel's information-state tensor

BOT_CLASSES = {"low": LowBot, "cautious": CautiousBot, "shooter": ShooterBot, "opportunist": OpportunistBot}
MOVERS = ["random", "low", "cautious", "shooter", "opportunist"]
PICKERS = ["low", "cautious", "shooter", "opportunist"]  # the order of each step's picks in rules.json


# ---- Dealing and playing ----

def new_hand(pass_dir, hands):
    """OpenSpiel's state after the chance moves: the pass direction, then the 52 cards
    (the k-th card dealt goes to seat k % 4)."""
    state = GAME.new_initial_state()
    state.apply_action(pass_dir)
    for k in range(52):
        state.apply_action(hands[k % 4][k // 4])
    assert not state.is_chance_node()
    return state


def random_hands(rng):
    deck = rng.permutation(52)
    return [sorted(int(card) for card in deck[seat::4]) for seat in range(4)]


def build_hands(rng, fixed):
    """fixed: {seat: some cards}. The rest of the deck fills every seat up to 13 cards."""
    used = {card for cards in fixed.values() for card in cards}
    rest = [card for card in range(52) if card not in used]
    rng.shuffle(rest)
    hands = []
    for seat in range(4):
        cards = [int(card) for card in fixed.get(seat, [])]
        while len(cards) < 13:
            cards.append(int(rest.pop()))
        hands.append(sorted(cards))
    assert not rest and sorted(sum(hands, [])) == list(range(52))
    return hands


def make_policy(name, rng):
    """A move policy: "random" or a rule bot (a new bot for each hand and seat)."""
    if name == "random":
        return lambda state: int(rng.choice(state.legal_actions()))
    return BOT_CLASSES[name]().pick


def random_movers(rng):
    return [MOVERS[k] for k in rng.integers(len(MOVERS), size=4)]


def scripted(passes, then):
    """Passes these cards first (in order), then lets the policy `then` move."""
    queue = [int(card) for card in passes]

    def policy(state):
        if queue and len(state.history()) < PASS_DONE:
            return queue.pop(0)
        return then(state)
    return policy


def is_passing(state):
    history = state.history()
    return history[0] != 0 and len(history) < PASS_DONE


def shuffled(rng, cards):
    cards = list(cards)
    rng.shuffle(cards)
    return [int(card) for card in cards]


# ---- engine.json ----

def situations(state, legal):
    """Names of the rare rules the coming move tests. Each one is checked against OpenSpiel's
    own legal moves, so the counts are about real cases."""
    history = state.history()
    first_play = DEAL_DONE if history[0] == 0 else PASS_DONE
    if len(history) < first_play:
        return []
    plays = history[first_play:]
    n = len(plays)
    info = state.information_state_tensor(state.current_player())
    hand = [card for card in range(52) if info[HAND_SLICE][card]]
    hearts = [card for card in hand if card % 4 == HEARTS]
    others = [card for card in hand if card % 4 != HEARTS]
    broken = any(is_penalty(card) for card in plays)
    found = []
    if 1 <= n <= 3 and not any(card % 4 == CLUBS for card in hand):  # first trick (2♣ led), can't follow
        if all(is_penalty(card) for card in hand):
            assert legal == hand
            found.append("first trick, can't follow, only hearts/Q♠ in hand")
        elif any(is_penalty(card) for card in hand):
            assert legal == [card for card in hand if not is_penalty(card)]
            found.append("first trick, can't follow, hearts/Q♠ held back")
    if n > 0 and n % 4 == 0:  # leading
        if not broken and not others:
            assert legal == hand
            found.append("lead with only hearts before they are broken")
        if not broken and others == [QUEEN_SPADES]:
            assert legal == [QUEEN_SPADES]
            found.append("must lead Q♠ (hearts not broken)")
        if not broken and QUEEN_SPADES in hand and len(others) > 1:
            assert QUEEN_SPADES in legal and not set(hearts) & set(legal)
            found.append("may lead Q♠ before hearts are broken")
        if QUEEN_SPADES in plays and not any(card % 4 == HEARTS for card in plays) and hearts and others:
            assert set(hearts) <= set(legal)
            found.append("Q♠ broke hearts: may lead a heart")
    return found


ENGINE_CASES = PASS_NAMES + [
    "moon shot",
    "first trick, can't follow, only hearts/Q♠ in hand",
    "first trick, can't follow, hearts/Q♠ held back",
    "lead with only hearts before they are broken",
    "must lead Q♠ (hearts not broken)",
    "may lead Q♠ before hearts are broken",
    "Q♠ broke hearts: may lead a heart",
]


def play_hand(tag, pass_dir, hands, policies):
    """Plays one hand in OpenSpiel and records everything the engine test replays."""
    state = new_hand(pass_dir, hands)
    rec = {"tag": tag, "passDir": pass_dir, "hands": hands, "players": [], "actions": [], "legal": [],
           "heartsBroken": [], "taken": []}
    seen = {PASS_NAMES[pass_dir]}
    while not state.is_terminal():
        player, legal = state.current_player(), state.legal_actions()
        seen.update(situations(state, legal))
        action = int(policies[player](state))
        assert action in legal
        rec["players"].append(player)
        rec["legal"].append(legal)
        rec["actions"].append(action)
        rec["heartsBroken"].append(int(state.hearts_broken()))
        rec["taken"].append([state.points(seat) for seat in range(4)])  # before the moon rule
        state.apply_action(action)
    rec["points"] = final_penalties(state)  # 26 - OpenSpiel's return
    if sorted(rec["points"]) == [0, 26, 26, 26]:
        seen.add("moon shot")
    return rec, seen


def engine_vectors():
    rng = np.random.default_rng(20261209)
    out = []

    def add(tag, pass_dir, hands, policies):
        out.append(play_hand(tag, pass_dir, hands, policies))

    # Uniform random moves
    for i in range(180):
        add("random", i % 4, random_hands(rng), [make_policy("random", rng)] * 4)
    # Mixes of rule bots and random moves
    for i in range(140):
        seats = random_movers(rng)
        add("mix:" + ",".join(seats), i % 4, random_hands(rng), [make_policy(name, rng) for name in seats])
    # A Shooter against 3 Cautious bots: it takes the moon in about 30% of hands
    # (against 3 Low bots only in about 1 hand in 200, so only a few of those)
    for i in range(64):
        seats = ["cautious" if i < 48 else "low"] * 4
        seats[i % 4] = "shooter"
        add("mix:" + ",".join(seats), (i // 4) % 4, random_hands(rng), [make_policy(name, rng) for name in seats])

    # Deals built by hand, for rules that random deals almost never reach. Seat x is the special seat.
    for i in range(32):
        x, pass_dir, with_queen = i % 4, (i // 4) % 4, i >= 16
        seats = random_movers(rng)
        movers = [make_policy(name, rng) for name in seats]
        points = shuffled(rng, ALL_HEARTS + [QUEEN_SPADES] if with_queen else ALL_HEARTS)
        plain = shuffled(rng, PLAIN)
        top = [ACE_CLUBS] + ([QUEEN_SPADES] if with_queen else [])
        hearts = shuffled(rng, ALL_HEARTS)[:13 - len(top)]
        if pass_dir == 0:
            # 1. x holds 13 point cards: in the first trick it can't follow and has nothing else
            add("built: only points in the first trick", 0, build_hands(rng, {x: points[:13]}), movers)
            # 2. x holds A♣ and hearts (and maybe Q♠): it wins trick 1 with A♣, then must lead a heart
            #    before hearts are broken (or the Q♠, its only other card)
            add("built: lead with only hearts", 0, build_hands(rng, {x: top + hearts}), movers)
            continue
        # The same two deals with passing: x passes 3 plain cards and gets 3 point cards from y
        y = (x - pass_dir) % 4
        policies = list(movers)
        policies[x] = scripted(plain[:3], movers[x])
        policies[y] = scripted(points[10:13], movers[y])
        hands = build_hands(rng, {x: points[:10] + plain[:3], y: points[10:13]})
        add("built: only points in the first trick (passing)", pass_dir, hands, policies)
        policies = list(movers)
        policies[x] = scripted(plain[:3], movers[x])
        policies[y] = scripted(hearts[-3:], movers[y])
        hands = build_hands(rng, {x: top + hearts[:-3] + plain[:3], y: hearts[-3:]})
        add("built: lead with only hearts (passing)", pass_dir, hands, policies)

    counts = Counter(name for _, seen in out for name in seen)
    return [rec for rec, _ in out], counts


# ---- encode.json ----

def sparse(values):
    """The nonzero numbers: indices of the 1s, and [index, value] pairs for the others
    (written in float32's shortest form, since they are float32 numbers)."""
    nonzero = np.flatnonzero(values)
    ones = [int(i) for i in nonzero if values[i] == 1]
    others = [[int(i), float(str(np.float32(values[i])))] for i in nonzero if values[i] != 1]
    return ones, others


ENCODE_FORMAT = ("Each step lists the nonzero numbers of encode_big() (1,040 numbers): 'ones' are the "
                 "indices whose value is 1, 'values' are [index, value] pairs for the other nonzero values. "
                 "encode() (595 numbers) equals its first 595 numbers (checked at every step), so the "
                 "indices below 595 give the small encoding.")


def encode_vectors():
    rng = np.random.default_rng(595)
    out = []
    for i in range(60):  # 15 hands per pass direction
        seats = ["random"] * 4 if i % 2 == 0 else random_movers(rng)
        pass_dir, hands = i % 4, random_hands(rng)
        policies = [make_policy(name, rng) for name in seats]
        state = new_hand(pass_dir, hands)
        actions, steps = [], []
        while not state.is_terminal():
            player = state.current_player()
            small, big = encode(state, player), encode_big(state, player)
            assert small.shape == (ENCODING_SIZE,) and big.shape == (BIG_SIZE,)
            assert np.array_equal(big[:ENCODING_SIZE], small)
            assert np.isin(small, [0, 1]).all()  # the small encoding is all 0s and 1s
            ones, others = sparse(big)
            steps.append({"player": player, "ones": ones, "values": others})
            action = int(policies[player](state))
            actions.append(action)
            state.apply_action(action)
        out.append({"passDir": pass_dir, "hands": hands, "actions": actions, "steps": steps})
    return out


# ---- rules.json ----

def rule_situations(state, opportunist):
    """Names of the bot branches the coming move reaches (from the state, not from the bots)."""
    legal = state.legal_actions()
    found = []
    ranks = [rank(card) for card in legal]
    if ranks.count(min(ranks)) > 1:
        found.append("tie on the lowest rank")
    if ranks.count(max(ranks)) > 1:
        found.append("tie on the highest rank")
    dangers = [danger(card) for card in legal]
    if dangers.count(max(dangers)) > 1:
        found.append("tie on the most dangerous card")
    if is_passing(state):
        found.append("passing")
    else:
        trick = current_trick(state)
        if not trick:
            found.append("leading")
        elif suit(legal[0]) != suit(trick[0]):
            found.append("can't follow")
            if all(is_penalty(card) for card in legal):
                found.append("can't follow, only hearts/Q♠")
        else:
            winning = max(rank(card) for card in trick if suit(card) == suit(trick[0]))
            found.append("can duck" if min(ranks) < winning else "can't duck")
            found.append("can win" if max(ranks) > winning else "can't win")
    seen = encode(state, state.current_player())
    others_took = seen[TAKEN][14:].any()
    if opportunist.shooting:
        found.append("opportunist gave up the moon" if others_took else "opportunist going for the moon")
    return found


RULE_CASES = ["tie on the lowest rank", "tie on the highest rank", "tie on the most dangerous card",
              "passing", "leading", "can't follow", "can't follow, only hearts/Q♠", "can duck", "can't duck",
              "can win", "can't win", "opportunist going for the moon", "opportunist gave up the moon"]


def rules_vectors():
    rng = np.random.default_rng(41)
    low, cautious, shooter = LowBot(), CautiousBot(), ShooterBot()  # they keep no state between moves
    games, counts = [], Counter()
    for i in range(400):
        seats = random_movers(rng)
        for seat in rng.choice(4, size=2, replace=False) if i % 2 == 0 else []:
            seats[seat] = "opportunist"  # several Opportunist seats
        pass_dir, hands = i % 4, random_hands(rng)
        opportunists = [OpportunistBot() for _ in range(4)]  # one per seat, asked at every one of its moves
        state = new_hand(pass_dir, hands)
        actions, picks = [], []
        while not state.is_terminal():
            player = state.current_player()
            pick = [low.pick(state), cautious.pick(state), shooter.pick(state), opportunists[player].pick(state)]
            counts.update(rule_situations(state, opportunists[player]))
            name = seats[player]
            action = int(rng.choice(state.legal_actions())) if name == "random" else pick[PICKERS.index(name)]
            assert action in state.legal_actions()
            picks.append([int(card) for card in pick])
            actions.append(action)
            state.apply_action(action)
        games.append({"passDir": pass_dir, "hands": hands, "seats": seats, "actions": actions, "picks": picks})
    return games, counts


# ---- Saving ----

def write(name, header, key, items):
    """A JSON file with one record per line."""
    lines = [json.dumps(item, separators=(",", ":"), ensure_ascii=False) for item in items]
    head = "".join(f"{json.dumps(k)}:{json.dumps(v, ensure_ascii=False)},\n" for k, v in header.items())
    path = OUT / name
    path.write_text("{\n" + head + json.dumps(key) + ":[\n" + ",\n".join(lines) + "\n]}\n", encoding="utf-8")
    print(f"wrote {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}: "
          f"{len(items)} records, {path.stat().st_size / 1e6:.2f} MB")


def report(title, counts, names):
    print(title)
    for name in names:
        print(f"  {counts[name]:5d}  {name}")
    missing = [name for name in names if counts[name] == 0]
    if missing:
        raise SystemExit(f"no case found for: {missing}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    note = "Made by scripts/web_vectors.py from OpenSpiel and the repo's Python code. Do not edit."

    hands, counts = engine_vectors()
    report(f"engine.json: hands that hit each case (of {len(hands)})", counts, ENGINE_CASES)
    write("engine.json", {"note": note, "cases": {name: counts[name] for name in ENGINE_CASES}}, "hands", hands)

    encoded = encode_vectors()
    steps = sum(len(hand["steps"]) for hand in encoded)
    write("encode.json", {"note": note, "format": ENCODE_FORMAT, "decisions": steps}, "hands", encoded)

    games, counts = rules_vectors()
    report(f"rules.json: decisions that hit each case (of {sum(len(g['actions']) for g in games)})", counts, RULE_CASES)
    write("rules.json", {"note": note, "picks": PICKERS, "cases": {name: counts[name] for name in RULE_CASES}},
          "games", games)


if __name__ == "__main__":
    main()
