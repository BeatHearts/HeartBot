// The numbers our networks see, exactly as src/envs/encoding.py builds them:
// 595 numbers (encode), or 1,040 with big = true (encode_big, --big-input).
// Only what the player may know is used. Seats are relative to the player:
// who = (seat - player + 4) % 4, so 0 = me, 1 = left, 2 = across, 3 = right.

import { NUM_CARDS, QUEEN_SPADES, cardPoints, isPenalty } from './cards.js';

// Where each block starts
export const HAND = 0; // 52: cards held now
export const PHASE = 52; // 2: [1, 0] while passing, else [0, 1]
export const PASS_DIR = 54; // 4: none, left, across, right
export const PASSED = 58; // 52: cards I passed so far
export const RECEIVED = 110; // 52: cards I received (empty until all 4 seats have passed)
export const EARLIER = 162; // 4 x 52 (row = who): cards each seat played in completed tricks
export const CURRENT = 370; // 3 x 52 (left, across, right): cards on the table in the incomplete trick
export const TAKEN = 526; // 4 x 14 (row = who won): hearts by rank, then Q♠
export const HEARTS_BROKEN = 582; // 1: a heart or Q♠ has been played
export const MISSING = 583; // 3 x 4 (left, across, right x led suit): failed to follow that suit
export const SMALL_SIZE = 595;
// big only
export const PLAYED_IN = 595; // 52: (trick index + 1) / 13 for every played card
export const LEADER = 647; // 13 x 4 (trick x who): who led each trick
export const WON = 699; // 4 x 52 (row = who won): every card of each completed trick
export const SEAT_POINTS = 907; // 4: each seat's points so far / 26
export const TRICK_NUMBER = 911; // 13: completed tricks, one-hot (zero while passing)
export const POSITION = 924; // 4: cards already on the table, one-hot (zero while passing)
export const WINNING = 928; // 4: who is winning the incomplete trick (zero when none)
export const TABLE_POINTS = 932; // 1: points on the table / 26
export const UNSEEN = 933; // 52: not in my hand, not passed by me, not played
export const PASSED_LEFT = 985; // 52: my passed cards not played yet
export const PASS_STEP = 1037; // 3: cards I have passed (0, 1, 2), one-hot, only while passing
export const BIG_SIZE = 1040;

// The 14 penalty cards: the 13 hearts by rank, then Q♠
function penaltyIndex(card) {
  return card === QUEEN_SPADES ? 13 : card >> 2;
}

// Returns a Float32Array of 595 numbers (1,040 when big) for the player about to move
export function encode(state, player, big = false) {
  if (player !== state.currentPlayer) throw new Error('encode() is for the player about to move');
  const x = new Float32Array(big ? BIG_SIZE : SMALL_SIZE);
  const passDir = state.passDir;
  // Passing: there is a pass this hand and the cards have not been handed over yet
  const passing = state.phase === 'pass';

  for (let card = 0; card < NUM_CARDS; card++) if (state.holderOf(card) === player) x[HAND + card] = 1;
  x[PHASE + (passing ? 0 : 1)] = 1;
  x[PASS_DIR + passDir] = 1;
  const myPassed = state.passed(player);
  for (const card of myPassed) x[PASSED + card] = 1;
  for (const card of state.received(player)) x[RECEIVED + card] = 1;

  // Walk through the tricks, the incomplete one included
  const n = state.numCardsPlayed;
  let heartsBroken = 0;
  const seatPoints = [0, 0, 0, 0]; // by who: points in the tricks they won
  let tablePoints = 0;
  for (let t = 0; t * 4 < n; t++) {
    const start = t * 4;
    const end = Math.min(start + 4, n);
    const complete = end - start === 4;
    const ledSuit = state.playedCard(start) & 3;
    // Who won the trick (or is winning it): the highest card of the suit led
    let winnerSeat = state.playedSeat(start);
    let bestRank = state.playedCard(start) >> 2;
    for (let i = start + 1; i < end; i++) {
      const card = state.playedCard(i);
      if ((card & 3) === ledSuit && card >> 2 > bestRank) {
        bestRank = card >> 2;
        winnerSeat = state.playedSeat(i);
      }
    }
    const winner = (winnerSeat - player + 4) % 4;
    if (big) x[LEADER + t * 4 + ((state.playedSeat(start) - player + 4) % 4)] = 1;

    for (let i = start; i < end; i++) {
      const card = state.playedCard(i);
      const who = (state.playedSeat(i) - player + 4) % 4;
      if (big) x[PLAYED_IN + card] = (t + 1) / 13;
      if (isPenalty(card)) heartsBroken = 1;
      if (who !== 0 && (card & 3) !== ledSuit) x[MISSING + (who - 1) * 4 + ledSuit] = 1;
      if (complete) {
        x[EARLIER + who * 52 + card] = 1;
        if (isPenalty(card)) x[TAKEN + winner * 14 + penaltyIndex(card)] = 1;
        if (big) x[WON + winner * 52 + card] = 1;
        seatPoints[winner] += cardPoints(card);
      } else {
        // who is never 0 here: the player to move has not played in the trick on the table
        x[CURRENT + (who - 1) * 52 + card] = 1;
        tablePoints += cardPoints(card);
      }
    }
    if (!complete && big) x[WINNING + winner] = 1;
  }
  x[HEARTS_BROKEN] = heartsBroken;
  if (!big) return x;

  for (let who = 0; who < 4; who++) x[SEAT_POINTS + who] = seatPoints[who] / 26;
  if (passing) {
    x[PASS_STEP + Math.min(myPassed.length, 2)] = 1;
  } else {
    x[TRICK_NUMBER + (n >> 2)] = 1; // tricks completed so far
    x[POSITION + (n % 4)] = 1; // cards already on the table
  }
  x[TABLE_POINTS] = tablePoints / 26;
  const passedByMe = new Uint8Array(NUM_CARDS);
  for (const card of myPassed) passedByMe[card] = 1;
  for (let card = 0; card < NUM_CARDS; card++) {
    const notPlayed = x[PLAYED_IN + card] === 0;
    if (notPlayed && passedByMe[card]) x[PASSED_LEFT + card] = 1;
    if (notPlayed && !passedByMe[card] && x[HAND + card] === 0) x[UNSEEN + card] = 1;
  }
  return x;
}
