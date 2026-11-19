"""Scoring helpers for one hand of Hearts."""

TOTAL_POINTS = 26  # 13 hearts at 1 point each, plus 13 for the Q of spades


def final_penalties(state):
    """Each player's final penalty, after the moon rule.

    OpenSpiel's returns are 26 - penalty, so penalty = 26 - return.
    """
    if not state.is_terminal():
        raise ValueError("the hand is not finished yet")
    return [int(TOTAL_POINTS - r) for r in state.returns()]


def moon_shooter(penalties):
    """The seat that shot the moon, or None if nobody did.

    A normal hand adds up to 26. A moon hand adds up to 0 + 26 + 26 + 26 = 78.
    """
    if sum(penalties) == 3 * TOTAL_POINTS:
        return penalties.index(0)
    return None


def raw_points(penalties):
    """The points each player actually took, before the moon rule."""
    shooter = moon_shooter(penalties)
    if shooter is None:
        return list(penalties)
    return [TOTAL_POINTS if seat == shooter else 0 for seat in range(4)]
