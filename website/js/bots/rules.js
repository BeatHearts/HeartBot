// Simple rule bots, ported exactly from src/opponents/rule_bots.py, test_rule_bots.py
// and random_bot.py (tie-breaks included).
//
// Low: plays its lowest card and passes its highest. Very passive.
// Cautious: ducks under the winning card when it can, and dumps Q♠ and hearts when it can't follow.
// Shooter: goes for the moon every hand. Keeps its high cards and wins every trick it can.
// Opportunist: plays like the Shooter when its hand is strong, otherwise like Cautious.
//
// Every bot has pick(state) -> card id, and after each pick its `thought` is
// {kind: 'rule', card, style: short text saying why}.
// They only use what their seat may know: their own cards and the cards played.

import { HEARTS, KING_SPADES, ACE_SPADES, QUEEN_SPADES, QUEEN, rank, suit, isPenalty } from '../game/cards.js';
import { makeRng, randomSeed } from '../game/rng.js';

// Python's max(cards, key=...) and min(...) return the FIRST best card, and legal cards are ascending
function firstMax(cards, key) {
  let best = cards[0];
  let bestKey = key(best);
  for (let i = 1; i < cards.length; i++) {
    const k = key(cards[i]);
    if (k > bestKey) {
      best = cards[i];
      bestKey = k;
    }
  }
  return best;
}

function firstMin(cards, key) {
  let best = cards[0];
  let bestKey = key(best);
  for (let i = 1; i < cards.length; i++) {
    const k = key(cards[i]);
    if (k < bestKey) {
      best = cards[i];
      bestKey = k;
    }
  }
  return best;
}

// How much a cautious player wants to get rid of a card: Q♠ first, then K♠ and A♠
// (they can win the Q♠), then hearts, then high cards
export function danger(card) {
  if (card === QUEEN_SPADES) return 300;
  if (card === KING_SPADES || card === ACE_SPADES) return 200 + rank(card);
  if (suit(card) === HEARTS) return 100 + rank(card);
  return rank(card);
}

// Highest rank of the led suit among the cards on the table
function winningRank(trick) {
  const led = suit(trick[0]);
  let best = -1;
  for (const card of trick) if (suit(card) === led && rank(card) > best) best = rank(card);
  return best;
}

function think(bot, card, style) {
  bot.thought = { kind: 'rule', card, style };
  return card;
}

export class RandomBot {
  // rng(): float in [0, 1); a fresh random one when left out
  constructor(rng) {
    this.rng = rng || makeRng(randomSeed());
    this.thought = null;
  }

  pick(state) {
    const legal = state.legalActions();
    return think(this, legal[Math.floor(this.rng() * legal.length)], 'a random legal card');
  }
}

export class LowBot {
  constructor() { this.thought = null; }

  pick(state) {
    const legal = state.legalActions();
    if (state.phase === 'pass') return think(this, firstMax(legal, rank), 'passes its highest card');
    return think(this, firstMin(legal, rank), 'plays its lowest card');
  }
}

export class CautiousBot {
  constructor() { this.thought = null; }

  pick(state) {
    const legal = state.legalActions();
    if (state.phase === 'pass') return think(this, firstMax(legal, danger), 'passes its most dangerous card');
    const trick = state.currentTrickCards();
    if (trick.length === 0) return think(this, firstMin(legal, rank), 'leads a low card');
    if (suit(legal[0]) !== suit(trick[0])) {
      return think(this, firstMax(legal, danger), "can't follow suit: dumps its most dangerous card");
    }
    const winning = winningRank(trick);
    const under = legal.filter((card) => rank(card) < winning);
    if (under.length > 0) return think(this, firstMax(under, rank), 'ducks under the winning card');
    return think(this, firstMax(legal, rank), "can't duck: plays its highest card");
  }
}

export class ShooterBot {
  constructor() { this.thought = null; }

  pick(state) {
    const legal = state.legalActions();
    if (state.phase === 'pass') return think(this, firstMin(legal, rank), 'passes a low card, keeps the high ones');
    const trick = state.currentTrickCards();
    if (trick.length === 0) return think(this, firstMax(legal, rank), 'leads a high card to win the trick');
    if (suit(legal[0]) !== suit(trick[0])) {
      const safe = legal.filter((card) => !isPenalty(card));
      return think(this, firstMin(safe.length ? safe : legal, rank), "can't follow suit: throws a low card, keeps the points");
    }
    const winning = winningRank(trick);
    const best = firstMax(legal, rank);
    if (rank(best) > winning) return think(this, best, 'wins the trick');
    return think(this, firstMin(legal, rank), "can't win: plays its lowest card");
  }
}

const STRONG = 5; // queens, kings and aces needed to try for the moon

// Use one Opportunist per seat: it remembers its choice during the hand
export class OpportunistBot {
  constructor() {
    this.cautious = new CautiousBot();
    this.shooter = new ShooterBot();
    this.shooting = false;
    this.thought = null;
  }

  pick(state) {
    const seat = state.currentPlayer;
    const hand = state.hand(seat);
    if (hand.length === 13) {
      // A new hand, and again after passing: count the queens, kings and aces
      this.shooting = hand.filter((card) => rank(card) >= QUEEN).length >= STRONG;
    }
    // Someone else won a penalty card in a completed trick: the moon is lost
    const points = state.pointsTaken();
    const othersTookPoints = points.some((p, s) => s !== seat && p > 0);
    const bot = this.shooting && !othersTookPoints ? this.shooter : this.cautious;
    const card = bot.pick(state);
    const mood = bot === this.shooter ? 'going for the moon' : 'playing safe';
    return think(this, card, `${mood}: ${bot.thought.style}`);
  }
}

export const RULE_BOTS = { random: RandomBot, low: LowBot, cautious: CautiousBot, shooter: ShooterBot, opportunist: OpportunistBot };
