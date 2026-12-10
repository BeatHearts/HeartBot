// Words about the game: the short reason by a card you can't play, the captions under the
// trick, and full sentences for screen readers. Pure functions, no DOM.

import { cardLongName, cardPoints, SUIT_SYMBOLS } from '../game/cards.js';

export const PASS_WORDS = ['keep', 'left', 'across', 'right']; // index = pass direction

export const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

// "Queen of spades, 13 points": the label of a card in your hand
export function cardAria(card) {
  const name = cardLongName(card);
  const label = name[0].toUpperCase() + name.slice(1);
  const pts = cardPoints(card);
  return pts ? `${label}, ${plural(pts, 'point')}` : label;
}

// Which play rule is in force (mirrors HeartsState._playMode, with public getters only).
// One of: 'follow', 'two-clubs', 'no-points', 'any-first', 'no-hearts', 'hearts-only', 'lead-any', 'any'
export function playRule(state, seat = state.currentPlayer) {
  const n = state.numCardsPlayed;
  const hand = state.hand(seat);
  const led = state.ledSuit;
  if (n % 4 !== 0 && hand.some((c) => (c & 3) === led)) return 'follow';
  if (n === 0) return 'two-clubs';
  const nonHearts = hand.filter((c) => (c & 3) !== 2);
  if (n < 4) return nonHearts.some((c) => c !== 43) ? 'no-points' : 'any-first';
  if (n % 4 === 0) {
    if (!state.heartsBroken && nonHearts.length > 0) return 'no-hearts';
    return !state.heartsBroken ? 'hearts-only' : 'lead-any';
  }
  return 'any';
}

// Why this card can't be played now, in a few words (null when it can)
export function reasonShort(state, card, seat = 0) {
  if (state.isTerminal() || state.currentPlayer !== seat) return 'Wait for your turn';
  if (state.phase === 'pass' || state.isLegal(card)) return null;
  const rule = playRule(state, seat);
  if (rule === 'follow') return `Follow suit: you have ${SUIT_SYMBOLS[state.ledSuit]}`;
  if (rule === 'two-clubs') return '2♣ leads the first trick';
  if (rule === 'no-points') return 'No points on the first trick';
  if (rule === 'no-hearts') return 'Hearts aren’t broken yet';
  return 'You can’t play that now';
}

// The same reason as a sentence, for screen readers
export function reasonLong(state, card, seat = 0) {
  const short = reasonShort(state, card, seat);
  if (!short) return null;
  const rule = playRule(state, seat);
  if (rule === 'follow') {
    const s = ['clubs', 'diamonds', 'hearts', 'spades'][state.ledSuit];
    return `Follow suit: ${s} were led and you have one.`;
  }
  if (rule === 'two-clubs') return 'The two of clubs leads the first trick.';
  if (rule === 'no-points') return 'No hearts or queen of spades on the first trick.';
  return `${short}.`;
}

// ---- Sentences for screen readers ----

export function playSpoken(name, card, lead) {
  const you = name === 'You';
  const verb = you ? (lead ? 'lead' : 'play') : (lead ? 'leads' : 'plays');
  return `${name} ${verb} the ${cardLongName(card)}.`;
}

export function trickSpoken(name, points, queen) {
  const takes = name === 'You' ? 'take' : 'takes';
  if (queen) return `${name} ${takes} the queen of spades: ${plural(points, 'point')}.`;
  if (points) return `${name} ${takes} the trick and ${plural(points, 'point')}.`;
  return `${name} ${takes} the trick.`;
}

export function turnSpoken(state) {
  const rule = playRule(state, 0);
  const led = ['clubs', 'diamonds', 'hearts', 'spades'][state.ledSuit] || '';
  switch (rule) {
    case 'two-clubs': return 'Your turn. You have the two of clubs, so you lead it.';
    case 'follow': return `Your turn. ${led[0].toUpperCase()}${led.slice(1)} were led; follow suit.`;
    case 'no-points': return 'Your turn. No clubs: play anything but a heart or the queen of spades.';
    case 'no-hearts': return 'Your lead. Hearts aren’t broken yet, so lead another suit.';
    case 'hearts-only': return 'Your lead. You only have hearts, so lead one.';
    case 'lead-any': return 'Your lead. Play any card.';
    case 'any-first': return 'Your turn. You only have point cards, so any card goes.';
    default: return `Your turn. No ${led}, so any card goes.`;
  }
}

// "Pass 3 cards left ←"
export function passPrompt(dir) {
  const arrows = ['', '←', '↑', '→'];
  return `Pass 3 cards ${PASS_WORDS[dir]} ${arrows[dir]}`;
}
