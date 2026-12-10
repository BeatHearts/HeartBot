// Match: hands, pass directions and scores over a whole game.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { Match } from '../../website/js/game/match.js';
import { makeRng } from '../../website/js/game/rng.js';
import { CautiousBot, LowBot, OpportunistBot, ShooterBot } from '../../website/js/bots/rules.js';

function playHand(match, bots) {
  const state = match.startHand();
  while (!state.isTerminal()) state.apply(bots[state.currentPlayer].pick(state));
  return match.finishHand();
}

function playGame(seed, options = {}) {
  const match = new Match({ rng: makeRng(seed), ...options });
  const bots = [new CautiousBot(), new LowBot(), new ShooterBot(), new OpportunistBot()];
  const results = [];
  while (!match.isOver()) results.push(playHand(match, bots));
  return { match, results };
}

test('a full game to 100: pass cycle, scores, history and winners', () => {
  const { match, results } = playGame(7);
  assert.equal(match.handIndex, results.length);
  assert.equal(match.history.length, results.length);
  match.history.forEach((hand, i) => {
    assert.equal(hand.passDir, [1, 3, 2, 0][i % 4], 'left, right, across, no pass, repeating');
    assert.deepEqual(hand.penalties, results[i].penalties);
    assert.equal(hand.moonShooter, results[i].moonShooter);
    const sum = hand.penalties.reduce((a, b) => a + b, 0);
    assert.equal(sum, hand.moonShooter === null ? 26 : 78);
    assert.equal(hand.pointsTaken.reduce((a, b) => a + b, 0), 26);
  });
  for (let seat = 0; seat < 4; seat++) {
    assert.equal(match.scores[seat], match.history.reduce((total, hand) => total + hand.penalties[seat], 0));
  }
  assert.ok(match.isOver());
  assert.ok(Math.max(...match.scores) >= 100);
  results.slice(0, -1).forEach((r) => assert.equal(r.gameOver, false));
  const last = results.at(-1);
  assert.equal(last.gameOver, true);
  assert.deepEqual(last.winners, match.winners());
  const best = Math.min(...match.scores);
  assert.deepEqual(match.winners(), [0, 1, 2, 3].filter((seat) => match.scores[seat] === best));
  assert.throws(() => match.startHand(), /game is over/);
});

test('the same seed gives the same game', () => {
  const a = playGame(11).match;
  const b = playGame(11).match;
  assert.deepEqual(a.scores, b.scores);
  assert.deepEqual(a.history, b.history);
});

test('a hand must be finished before the next one, and only once', () => {
  const match = new Match({ rng: makeRng(1) });
  assert.throws(() => match.finishHand(), /no hand/);
  const state = match.startHand();
  assert.equal(match.state, state);
  assert.equal(state.passDir, 1);
  assert.throws(() => match.finishHand(), /not over/);
  assert.throws(() => match.startHand(), /finish the current hand/);
  const bots = [new LowBot(), new LowBot(), new LowBot(), new LowBot()];
  while (!state.isTerminal()) state.apply(bots[state.currentPlayer].pick(state));
  const result = match.finishHand();
  assert.equal(result.gameOver, false);
  assert.deepEqual(result.winners, []);
  assert.throws(() => match.finishHand(), /no hand/);
  assert.equal(match.startHand().passDir, 3, 'the second hand passes right');
});

test('a custom target and pass cycle', () => {
  const { match, results } = playGame(5, { target: 30, passCycle: [0] });
  assert.ok(match.history.every((hand) => hand.passDir === 0));
  assert.ok(Math.max(...match.scores) >= 30);
  assert.ok(results.length >= 2 || match.history[0].moonShooter !== null);
  assert.throws(() => new Match({ passCycle: [5] }));
  assert.throws(() => new Match({ target: 0 }));
});

test('ties: every seat with the lowest total wins', () => {
  const match = new Match({ rng: makeRng(2) });
  match.scores = [40, 101, 40, 77];
  assert.ok(match.isOver());
  assert.deepEqual(match.winners(), [0, 2]);
});
