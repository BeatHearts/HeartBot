// One hand of Hearts, with the same rules as OpenSpiel's "hearts" game at its default
// settings (open_spiel/games/hearts/hearts.cc): pass 3 cards, no points on the first trick,
// hearts must be broken before they are led, and Q♠ breaks hearts.
//
// Seats 0..3; play goes to seat + 1. Pass direction: 0 none, 1 left (cards go to seat + 1),
// 2 across (seat + 2), 3 right (seat + 3). A card id is rank * 4 + suit (see cards.js).

import {
  NUM_CARDS, TWO_CLUBS, QUEEN_SPADES, HEARTS, TOTAL_POINTS,
  cardName, cardPoints, isPenalty,
} from './cards.js';
import { shuffle } from './rng.js';

const PASS = 0;
const PLAY = 1;
const DONE = 2;
const PHASE_NAMES = ['pass', 'play', 'done'];
const PASS_SIZE = 3; // cards each seat passes
const ALL_PASSED = 12; // 4 seats x 3 cards

// Which cards of the player's hand are legal right now (see playMode)
const ANY = 0; // every card in hand
const FOLLOW = 1; // only the led suit
const TWO_CLUBS_ONLY = 2; // the first card of the hand
const NO_POINTS = 3; // first trick and can't follow: no hearts, no Q♠
const NO_HEARTS = 4; // leading before hearts are broken

const UNINITIALIZED = Symbol('uninitialized'); // used by clone()

export class HeartsState {
  // hands: 4 arrays of 13 card ids (seat 0 first). passDir: 0 none, 1 left, 2 across, 3 right.
  constructor({ hands, passDir = 0 } = {}) {
    if (hands === UNINITIALIZED) return;
    if (!Number.isInteger(passDir) || passDir < 0 || passDir > 3) {
      throw new Error(`pass direction must be 0, 1, 2 or 3, not ${passDir}`);
    }
    if (!Array.isArray(hands) || hands.length !== 4) throw new Error('need 4 hands');
    this._dealt = new Int8Array(NUM_CARDS).fill(-1); // seat each card was dealt to
    for (let seat = 0; seat < 4; seat++) {
      if (!hands[seat] || hands[seat].length !== 13) throw new Error(`seat ${seat} needs 13 cards`);
      for (const card of hands[seat]) {
        if (!Number.isInteger(card) || card < 0 || card >= NUM_CARDS) throw new Error(`bad card ${card}`);
        if (this._dealt[card] !== -1) throw new Error(`${cardName(card)} was dealt twice`);
        this._dealt[card] = seat;
      }
    }
    this._passDir = passDir;
    this._holder = this._dealt.slice(); // seat holding each card now; -1 once passed (until received) or played
    this._suitCount = new Int8Array(16); // [seat * 4 + suit]: cards of that suit held now
    for (let card = 0; card < NUM_CARDS; card++) this._suitCount[this._dealt[card] * 4 + (card & 3)]++;
    this._passed = [[], [], [], []]; // cards each seat passed, in order
    this._numPassed = 0;
    this._order = new Int8Array(NUM_CARDS); // cards in the order they were played
    this._seats = new Int8Array(NUM_CARDS); // who played each of them
    this._numPlayed = 0;
    this._leaders = new Int8Array(13).fill(-1); // who led each trick
    this._winners = new Int8Array(13).fill(-1); // who won each trick (-1 until it is complete)
    this._trickPoints = new Int8Array(13); // points in each trick so far
    this._ledSuit = -1; // suit led in the trick on the table, -1 when none is in progress
    this._winningSeat = -1; // who is winning the trick on the table
    this._winningRank = -1;
    this._heartsBroken = false;
    this._points = new Int16Array(4); // points taken in completed tricks
    this._moves = new Int8Array(ALL_PASSED + NUM_CARDS); // every card passed or played, in order
    this._numMoves = 0;
    if (passDir === 0) {
      this._phase = PLAY;
      this._current = this._holder[TWO_CLUBS]; // the 2♣ leads
    } else {
      this._phase = PASS;
      this._current = 0; // seat 0 passes first, then 1, 2, 3
    }
  }

  // Shuffles and deals a new hand. rng() returns a float in [0, 1).
  // Without passDir the direction is random too (like OpenSpiel's first chance move).
  static deal(rng, passDir) {
    if (passDir === undefined) passDir = Math.floor(rng() * 4);
    const deck = shuffle(Array.from({ length: NUM_CARDS }, (_, i) => i), rng);
    const hands = [[], [], [], []];
    deck.forEach((card, k) => hands[k % 4].push(card)); // card k goes to seat k % 4, like OpenSpiel
    return new HeartsState({ hands, passDir });
  }

  clone() {
    const s = new HeartsState({ hands: UNINITIALIZED });
    s._dealt = this._dealt.slice();
    s._passDir = this._passDir;
    s._holder = this._holder.slice();
    s._suitCount = this._suitCount.slice();
    s._passed = this._passed.map((cards) => cards.slice());
    s._numPassed = this._numPassed;
    s._order = this._order.slice();
    s._seats = this._seats.slice();
    s._numPlayed = this._numPlayed;
    s._leaders = this._leaders.slice();
    s._winners = this._winners.slice();
    s._trickPoints = this._trickPoints.slice();
    s._ledSuit = this._ledSuit;
    s._winningSeat = this._winningSeat;
    s._winningRank = this._winningRank;
    s._heartsBroken = this._heartsBroken;
    s._points = this._points.slice();
    s._moves = this._moves.slice();
    s._numMoves = this._numMoves;
    s._phase = this._phase;
    s._current = this._current;
    return s;
  }

  // ---- Reading the state ----

  get phase() { return PHASE_NAMES[this._phase]; } // 'pass' | 'play' | 'done'
  get passDir() { return this._passDir; }
  get currentPlayer() { return this._phase === DONE ? -1 : this._current; } // seat to act
  get heartsBroken() { return this._heartsBroken; } // a heart or Q♠ has been played
  get numCardsPlayed() { return this._numPlayed; }
  get numTricksDone() { return this._numPlayed >> 2; }
  get ledSuit() { return this._ledSuit; } // suit led in the trick on the table, or -1
  get winningSeat() { return this._ledSuit < 0 ? -1 : this._winningSeat; } // who is winning it, or -1

  isTerminal() { return this._phase === DONE; }

  // Cards the seat holds now, ascending
  hand(seat) {
    const cards = [];
    for (let card = 0; card < NUM_CARDS; card++) if (this._holder[card] === seat) cards.push(card);
    return cards;
  }

  handSize(seat) {
    const c = this._suitCount;
    return c[seat * 4] + c[seat * 4 + 1] + c[seat * 4 + 2] + c[seat * 4 + 3];
  }

  // Seat holding the card now, or -1 (passed and not yet received, or played).
  // Private information: bots must only ask about their own cards.
  holderOf(card) { return this._holder[card]; }

  // The 13 cards dealt to the seat, ascending
  dealtHand(seat) {
    const cards = [];
    for (let card = 0; card < NUM_CARDS; card++) if (this._dealt[card] === seat) cards.push(card);
    return cards;
  }

  // Cards the seat passed, in the order it picked them
  passed(seat) { return this._passed[seat].slice(); }

  // Cards the seat received, ascending; [] until every seat has passed (and always [] with no passing)
  received(seat) {
    if (this._passDir === 0 || this._numPassed < ALL_PASSED) return [];
    return this._passed[(seat - this._passDir + 4) % 4].slice().sort((a, b) => a - b);
  }

  // The i-th card played in the hand (0-based), and the seat that played it
  playedCard(i) { return this._order[i]; }
  playedSeat(i) { return this._seats[i]; }

  // Every card passed or played so far, in order
  moves() { return Array.from(this._moves.subarray(0, this._numMoves)); }

  // One trick as a plain object: {index, leader, plays: [{seat, card}], winner, points, winningSeat}.
  // winner is null until the trick is complete; winningSeat is who is winning it so far.
  trick(index) {
    const start = index * 4;
    if (index < 0 || start >= this._numPlayed) return null;
    const end = Math.min(start + 4, this._numPlayed);
    const plays = [];
    for (let i = start; i < end; i++) plays.push({ seat: this._seats[i], card: this._order[i] });
    const complete = end - start === 4;
    return {
      index,
      leader: this._leaders[index],
      plays,
      winner: complete ? this._winners[index] : null,
      points: this._trickPoints[index],
      winningSeat: complete ? this._winners[index] : this._winningSeat,
    };
  }

  // All tricks so far, including the trick on the table once its first card is down
  get tricks() {
    const out = [];
    for (let t = 0; t * 4 < this._numPlayed; t++) out.push(this.trick(t));
    return out;
  }

  // The trick on the table (incomplete), or null
  currentTrick() {
    return this._numPlayed % 4 === 0 ? null : this.trick(this._numPlayed >> 2);
  }

  // Cards on the table in the incomplete trick, in play order ([] when none)
  currentTrickCards() {
    const cards = [];
    for (let i = this._numPlayed - (this._numPlayed % 4); i < this._numPlayed; i++) cards.push(this._order[i]);
    return cards;
  }

  lastCompletedTrick() {
    return this._numPlayed < 4 ? null : this.trick((this._numPlayed >> 2) - 1);
  }

  // Points each seat has taken in completed tricks (before the moon rule)
  pointsTaken() { return Array.from(this._points); }

  // Final points for the hand after the moon rule: whoever took all 26 scores 0 and
  // everyone else 26. OpenSpiel's returns are 26 minus these. Terminal states only.
  penalties() {
    const shooter = this.moonShooter();
    if (shooter === null) return Array.from(this._points);
    return [0, 1, 2, 3].map((seat) => (seat === shooter ? 0 : TOTAL_POINTS));
  }

  // The seat that took all 26 points, or null. Terminal states only.
  moonShooter() {
    if (this._phase !== DONE) throw new Error('the hand is not over yet');
    const seat = this._points.indexOf(TOTAL_POINTS);
    return seat < 0 ? null : seat;
  }

  // ---- Legal moves (same order and rules as OpenSpiel's PassLegalActions / PlayLegalActions) ----

  // Rules for the current player's play, checked in OpenSpiel's order
  _playMode() {
    const seat = this._current;
    const n = this._numPlayed;
    const c = this._suitCount;
    const base = seat * 4;
    // 1. Not leading and able to follow suit: must follow
    if (n % 4 !== 0 && c[base + this._ledSuit] > 0) return FOLLOW;
    // 2. The very first card of the hand: 2♣
    if (n === 0) return TWO_CLUBS_ONLY;
    const nonHearts = c[base] + c[base + 1] + c[base + 3];
    // 3. First trick and unable to follow: no hearts and no Q♠, if possible
    if (n < 4) {
      const safe = nonHearts - (this._holder[QUEEN_SPADES] === seat ? 1 : 0);
      return safe > 0 ? NO_POINTS : ANY;
    }
    // 4. Leading: no hearts until they are broken, if possible
    if (n % 4 === 0 && !this._heartsBroken && nonHearts > 0) return NO_HEARTS;
    // 5. Otherwise any card
    return ANY;
  }

  // Legal cards for the player to act, ascending ([] when the hand is over)
  legalActions() {
    const out = [];
    if (this._phase === DONE) return out;
    const seat = this._current;
    const holder = this._holder;
    if (this._phase === PASS) {
      for (let card = 0; card < NUM_CARDS; card++) if (holder[card] === seat) out.push(card);
      return out;
    }
    const mode = this._playMode();
    if (mode === FOLLOW) {
      for (let card = this._ledSuit; card < NUM_CARDS; card += 4) if (holder[card] === seat) out.push(card);
    } else if (mode === TWO_CLUBS_ONLY) {
      out.push(TWO_CLUBS);
    } else {
      for (let card = 0; card < NUM_CARDS; card++) {
        if (holder[card] === seat && allowed(mode, card)) out.push(card);
      }
    }
    return out;
  }

  isLegal(card) {
    if (this._phase === DONE || !Number.isInteger(card) || card < 0 || card >= NUM_CARDS) return false;
    if (this._holder[card] !== this._current) return false;
    if (this._phase === PASS) return true;
    const mode = this._playMode();
    if (mode === FOLLOW) return (card & 3) === this._ledSuit;
    if (mode === TWO_CLUBS_ONLY) return card === TWO_CLUBS;
    return allowed(mode, card);
  }

  // ---- Making a move ----

  // Passes or plays the card for the current player. Throws on an illegal card (the state is unchanged).
  apply(card) {
    if (!this.isLegal(card)) {
      const what = Number.isInteger(card) && card >= 0 && card < NUM_CARDS ? cardName(card) : String(card);
      const who = this._phase === DONE ? 'nobody (the hand is over)' : `seat ${this._current}`;
      throw new Error(`illegal card ${what} for ${who}`);
    }
    this._moves[this._numMoves++] = card;
    if (this._phase === PASS) this._pass(card);
    else this._play(card);
  }

  _pass(card) {
    const seat = this._current;
    this._passed[seat].push(card);
    this._holder[card] = -1; // a passed card leaves the hand right away
    this._suitCount[seat * 4 + (card & 3)]--;
    this._numPassed++;
    if (this._passed[seat].length === PASS_SIZE) this._current = seat + 1;
    if (this._numPassed === ALL_PASSED) {
      // Everyone has passed: hand over the cards, then the 2♣ leads
      for (let from = 0; from < 4; from++) {
        const to = (from + this._passDir) % 4;
        for (const c of this._passed[from]) {
          this._holder[c] = to;
          this._suitCount[to * 4 + (c & 3)]++;
        }
      }
      this._phase = PLAY;
      this._current = this._holder[TWO_CLUBS];
    }
  }

  _play(card) {
    const seat = this._current;
    const n = this._numPlayed;
    const t = n >> 2;
    const s = card & 3;
    const r = card >> 2;
    this._holder[card] = -1;
    this._suitCount[seat * 4 + s]--;
    this._order[n] = card;
    this._seats[n] = seat;
    if (n % 4 === 0) {
      // A new trick
      this._leaders[t] = seat;
      this._ledSuit = s;
      this._winningSeat = seat;
      this._winningRank = r;
      this._trickPoints[t] = cardPoints(card);
    } else {
      this._trickPoints[t] += cardPoints(card);
      if (s === this._ledSuit && r > this._winningRank) {
        this._winningSeat = seat;
        this._winningRank = r;
      }
    }
    if (isPenalty(card)) this._heartsBroken = true; // a heart, or Q♠
    this._numPlayed = n + 1;
    if ((n + 1) % 4 === 0) {
      // Trick complete: the highest card of the led suit wins it and leads next
      const winner = this._winningSeat;
      this._winners[t] = winner;
      this._points[winner] += this._trickPoints[t];
      this._current = winner;
      this._ledSuit = -1;
    } else {
      this._current = (seat + 1) % 4;
    }
    if (n + 1 === NUM_CARDS) this._phase = DONE;
  }
}

function allowed(mode, card) {
  if (mode === NO_POINTS) return (card & 3) !== HEARTS && card !== QUEEN_SPADES;
  if (mode === NO_HEARTS) return (card & 3) !== HEARTS;
  return true; // ANY
}
