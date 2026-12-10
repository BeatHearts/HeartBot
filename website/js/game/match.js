// A game of several hands, up to a target score. It knows nothing about the page:
// the UI decides who moves and calls state.apply(card); Match deals the hands and keeps the scores.
//
//   const match = new Match({ rng: makeRng(seed) });
//   let state = match.startHand();
//   ... play until state.isTerminal() ...
//   const result = match.finishHand(); // {penalties, moonShooter, gameOver, winners}

import { HeartsState } from './engine.js';
import { makeRng, randomSeed } from './rng.js';

export class Match {
  // target: the game ends when someone reaches it at the end of a hand.
  // passCycle: pass direction of each hand, repeating (1 left, 3 right, 2 across, 0 none).
  constructor({ target = 100, rng, passCycle = [1, 3, 2, 0] } = {}) {
    if (!(target > 0)) throw new Error('target must be positive');
    if (!passCycle.length || passCycle.some((d) => ![0, 1, 2, 3].includes(d))) {
      throw new Error('passCycle needs pass directions 0..3');
    }
    this.target = target;
    this.rng = rng || makeRng(randomSeed());
    this.passCycle = passCycle.slice();
    this.scores = [0, 0, 0, 0]; // total points of each seat
    this.history = []; // one {passDir, penalties, moonShooter, pointsTaken} per finished hand
    this.handIndex = 0; // hands finished so far, so also the index of the hand being played
    this.state = null; // the hand being played (or the last one, once finished)
    this._handOpen = false;
  }

  // Pass direction of hand number i (0-based)
  passDirFor(i) {
    return this.passCycle[i % this.passCycle.length];
  }

  // Deals the next hand with the next pass direction and returns its HeartsState
  startHand() {
    if (this._handOpen) throw new Error('finish the current hand first');
    if (this.isOver()) throw new Error('the game is over');
    this.state = HeartsState.deal(this.rng, this.passDirFor(this.handIndex));
    this._handOpen = true;
    return this.state;
  }

  // Once the hand is over: adds its points to the scores and records it
  finishHand() {
    if (!this._handOpen) throw new Error('no hand to finish');
    if (!this.state.isTerminal()) throw new Error('the hand is not over yet');
    const penalties = this.state.penalties();
    const moonShooter = this.state.moonShooter();
    for (let seat = 0; seat < 4; seat++) this.scores[seat] += penalties[seat];
    this.history.push({
      passDir: this.state.passDir,
      penalties,
      moonShooter,
      pointsTaken: this.state.pointsTaken(),
    });
    this.handIndex++;
    this._handOpen = false;
    const gameOver = this.isOver();
    return { penalties: penalties.slice(), moonShooter, gameOver, winners: gameOver ? this.winners() : [] };
  }

  // True when someone has reached the target (checked at the end of a hand)
  isOver() {
    return this.scores.some((score) => score >= this.target);
  }

  // Seats with the lowest total (more than one on a tie)
  winners() {
    const best = Math.min(...this.scores);
    return [0, 1, 2, 3].filter((seat) => this.scores[seat] === best);
  }
}
