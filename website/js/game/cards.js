// Cards, numbered 0..51 exactly like OpenSpiel: id = rank * 4 + suit.
// Suits: 0 clubs, 1 diamonds, 2 hearts, 3 spades.
// Ranks: 0 is a 2, ..., 8 is a 10, 9 J, 10 Q, 11 K, 12 A.
// So 2♣ = 0, Q♠ = 43, A♠ = 51.

export const NUM_CARDS = 52;
export const HEARTS = 2;
export const QUEEN = 10;

export const TWO_CLUBS = 0;
export const QUEEN_SPADES = 43;
export const KING_SPADES = 47;
export const ACE_SPADES = 51;

export const TOTAL_POINTS = 26; // 13 hearts at 1 point each, plus 13 for Q♠

export const SUIT_SYMBOLS = ['♣', '♦', '♥', '♠'];
export const SUIT_NAMES = ['clubs', 'diamonds', 'hearts', 'spades'];
export const SUIT_LETTERS = 'CDHS'; // OpenSpiel's letters
export const RANK_LABELS = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A'];
export const RANK_NAMES = ['two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten',
  'jack', 'queen', 'king', 'ace'];
export const RANK_LETTERS = '23456789TJQKA'; // OpenSpiel's letters

export function suit(card) {
  return card & 3;
}

export function rank(card) {
  return card >> 2;
}

export function cardId(suitIndex, rankIndex) {
  return rankIndex * 4 + suitIndex;
}

// A card that costs points: any heart, or Q♠
export function isPenalty(card) {
  return (card & 3) === HEARTS || card === QUEEN_SPADES;
}

// Points for taking the card: 1 per heart, 13 for Q♠
export function cardPoints(card) {
  if ((card & 3) === HEARTS) return 1;
  return card === QUEEN_SPADES ? 13 : 0;
}

// "Q♠", "10♥", "2♣"
export function cardName(card) {
  return RANK_LABELS[card >> 2] + SUIT_SYMBOLS[card & 3];
}

// "queen of spades"
export function cardLongName(card) {
  return `${RANK_NAMES[card >> 2]} of ${SUIT_NAMES[card & 3]}`;
}

// OpenSpiel's two letters: "QS", "TH", "2C"
export function cardCode(card) {
  return RANK_LETTERS[card >> 2] + SUIT_LETTERS[card & 3];
}

const SUIT_FROM_TEXT = { '♣': 0, '♦': 1, '♥': 2, '♠': 3, C: 0, D: 1, H: 2, S: 3 };

// Reads "Q♠", "QS", "qs", "10♥", "TH" or "th" back into a card id. Throws on anything else.
export function parseCard(text) {
  const t = String(text).trim().toUpperCase();
  const suitIndex = SUIT_FROM_TEXT[t.slice(-1)];
  const rankText = t.slice(0, -1);
  const rankIndex = rankText === '10' ? 8 : RANK_LETTERS.indexOf(rankText);
  if (suitIndex === undefined || rankText.length !== (rankText === '10' ? 2 : 1) || rankIndex < 0) {
    throw new Error(`not a card: ${text}`);
  }
  return cardId(suitIndex, rankIndex);
}

// Sort order for showing a hand: by suit (♣ ♦ ♠ ♥ alternates colours), then by rank
const DISPLAY_SUIT_ORDER = [0, 1, 3, 2];
export function compareForDisplay(a, b) {
  return DISPLAY_SUIT_ORDER[a & 3] - DISPLAY_SUIT_ORDER[b & 3] || (a >> 2) - (b >> 2);
}
