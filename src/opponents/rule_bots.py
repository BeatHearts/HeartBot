"""Simple rule-based opponents, each with its own style. Outside bots for training.

Low: plays its lowest card, and passes its highest cards. Very passive.
Cautious: the classic heuristic. Ducks under the winning card when it can, and
    dumps the Q♠ and hearts when it can't follow suit.
Shooter: goes for the moon every hand. Keeps its high cards and wins every trick it can.

They only use what their seat may know: their legal cards and the cards played.
Cards are numbered 0-51: suit = card % 4 (clubs, diamonds, hearts, spades),
rank = card // 4 (0 is a 2, 12 is an ace).
"""

from src.envs.encoding import DEAL_DONE, HEARTS, NO_PASS, PASS_DONE, QUEEN_SPADES, is_passing, is_penalty

KING_SPADES, ACE_SPADES = 47, 51


def suit(card):
    return card % 4


def rank(card):
    return card // 4


def current_trick(state):
    """The cards played so far in the trick on the table, in order."""
    history = state.history()
    plays = history[DEAL_DONE if history[0] == NO_PASS else PASS_DONE:]
    return plays[len(plays) - len(plays) % 4:]


def danger(card):
    """How much a cautious player wants to get rid of a card: the Q♠ first, then the
    K♠ and A♠ (they can win the Q♠), then hearts, then high cards."""
    if card == QUEEN_SPADES:
        return 300
    if card in (KING_SPADES, ACE_SPADES):
        return 200 + rank(card)
    if suit(card) == HEARTS:
        return 100 + rank(card)
    return rank(card)


class LowBot:
    def pick(self, state):
        legal = state.legal_actions()
        if is_passing(state):
            return max(legal, key=rank)  # pass the highest cards
        return min(legal, key=rank)


class CautiousBot:
    def pick(self, state):
        legal = state.legal_actions()
        if is_passing(state):
            return max(legal, key=danger)
        trick = current_trick(state)
        if not trick:
            return min(legal, key=rank)  # lead a low card
        led = suit(trick[0])
        if suit(legal[0]) != led:
            return max(legal, key=danger)  # can't follow suit: dump the most dangerous card
        winning = max(rank(card) for card in trick if suit(card) == led)
        under = [card for card in legal if rank(card) < winning]
        return max(under, key=rank) if under else max(legal, key=rank)  # duck if it can


class ShooterBot:
    def pick(self, state):
        legal = state.legal_actions()
        if is_passing(state):
            return min(legal, key=rank)  # keep the high cards
        trick = current_trick(state)
        if not trick:
            return max(legal, key=rank)  # lead a high card to win the trick
        led = suit(trick[0])
        if suit(legal[0]) != led:
            safe = [card for card in legal if not is_penalty(card)] or legal
            return min(safe, key=rank)  # can't follow suit: throw a low card, but keep the points
        winning = max(rank(card) for card in trick if suit(card) == led)
        best = max(legal, key=rank)
        return best if rank(best) > winning else min(legal, key=rank)  # win it if it can


RULE_BOTS = [LowBot(), CautiousBot(), ShooterBot()]


def add_rule_bot(bots, rng):
    """Version 2 training: swap one of the bots, picked at random, for a random rule bot."""
    bots = list(bots)
    bots[rng.integers(len(bots))] = RULE_BOTS[rng.integers(len(RULE_BOTS))]
    return bots
