// The JavaScript rules engine against OpenSpiel (vectors from scripts/web_vectors.py),
// plus a fuzz test of random hands. Run: node --test tests/web/

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { HeartsState } from '../../website/js/game/engine.js';
import { makeRng, shuffle } from '../../website/js/game/rng.js';
import { RandomBot } from '../../website/js/bots/rules.js';
import {
  QUEEN_SPADES, TWO_CLUBS, cardName, cardPoints, parseCard, rank, suit, cardCode, compareForDisplay,
} from '../../website/js/game/cards.js';

const vectors = JSON.parse(readFileSync(new URL('./vectors/engine.json', import.meta.url), 'utf8'));

function fail(where, message) {
  assert.fail(`${where}: ${message}`);
}

test('the vectors cover every edge case', () => {
  assert.ok(vectors.hands.length >= 400, 'at least 400 hands');
  for (const [name, count] of Object.entries(vectors.cases)) assert.ok(count > 0, `no hand with: ${name}`);
});

test('replays every OpenSpiel hand: players, legal moves, hearts broken, points', () => {
  let steps = 0;
  vectors.hands.forEach((hand, h) => {
    const state = new HeartsState({ hands: hand.hands, passDir: hand.passDir });
    for (let i = 0; i < hand.actions.length; i++) {
      const where = `hand ${h} (${hand.tag}), move ${i}`;
      if (state.currentPlayer !== hand.players[i]) fail(where, `player ${state.currentPlayer}, expected ${hand.players[i]}`);
      assert.deepEqual(state.legalActions(), hand.legal[i], where);
      if (state.heartsBroken !== (hand.heartsBroken[i] === 1)) fail(where, 'hearts broken differs');
      assert.deepEqual(state.pointsTaken(), hand.taken[i], where);

      // isLegal agrees with the legal list on every card
      const legal = new Set(hand.legal[i]);
      for (let card = 0; card < 52; card++) {
        if (state.isLegal(card) !== legal.has(card)) fail(where, `isLegal(${cardName(card)}) is wrong`);
      }
      // An illegal card throws and leaves the state as it was
      const seat = state.currentPlayer;
      const illegal = [state.hand(seat).find((c) => !legal.has(c)), state.hand((seat + 1) % 4)[0], 99, -1, 1.5]
        .filter((c) => c !== undefined);
      for (const card of illegal) {
        assert.throws(() => state.apply(card), /illegal card/, `${where}: card ${card}`);
      }
      assert.deepEqual(state.legalActions(), hand.legal[i], `${where}: state changed after an illegal card`);

      state.apply(hand.actions[i]);
      steps++;
    }
    const where = `hand ${h} (${hand.tag})`;
    assert.ok(state.isTerminal(), where);
    assert.equal(state.phase, 'done', where);
    assert.equal(state.currentPlayer, -1, where);
    assert.deepEqual(state.legalActions(), [], where);
    assert.deepEqual(state.penalties(), hand.points, where);
    const moon = hand.points.reduce((a, b) => a + b, 0) === 78;
    assert.equal(state.moonShooter(), moon ? hand.points.indexOf(0) : null, where);
    const taken = state.pointsTaken();
    assert.deepEqual(taken, moon ? hand.points.map((p) => (p === 0 ? 26 : 0)) : hand.points, where);
    assert.throws(() => state.apply(hand.actions.at(-1)), /illegal card/);
  });
  assert.ok(steps > 25000, `replayed ${steps} moves`);
});

test('trick winners match OpenSpiel (the winner leads next)', () => {
  let checked = 0;
  for (const hand of vectors.hands) {
    const state = new HeartsState({ hands: hand.hands, passDir: hand.passDir });
    hand.actions.forEach((card, i) => {
      state.apply(card);
      if (state.phase === 'play' && state.numCardsPlayed > 0 && state.numCardsPlayed % 4 === 0) {
        const trick = state.lastCompletedTrick();
        assert.equal(trick.winner, hand.players[i + 1]); // OpenSpiel's next player is the winner
        assert.equal(state.currentTrick(), null);
        checked++;
      }
    });
  }
  assert.ok(checked > 5000);
});

test('passing: cards leave the hand at once and arrive after the last pass', () => {
  for (const hand of vectors.hands.filter((x) => x.passDir !== 0).slice(0, 60)) {
    const state = new HeartsState({ hands: hand.hands, passDir: hand.passDir });
    for (let i = 0; i < 12; i++) {
      const seat = Math.floor(i / 3);
      assert.equal(state.phase, 'pass');
      assert.equal(state.currentPlayer, seat);
      assert.equal(state.hand(seat).length, 13 - (i % 3));
      for (let s = 0; s < 4; s++) assert.deepEqual(state.received(s), []);
      state.apply(hand.actions[i]);
      assert.ok(!state.hand(seat).includes(hand.actions[i]), 'the passed card left the hand');
      if (i < 11) assert.equal(state.holderOf(hand.actions[i]), -1, 'nobody holds it until all have passed');
    }
    assert.equal(state.phase, 'play');
    for (let seat = 0; seat < 4; seat++) {
      const from = (seat - hand.passDir + 4) % 4;
      assert.deepEqual(state.passed(from), hand.actions.slice(from * 3, from * 3 + 3));
      assert.deepEqual(state.received(seat), state.passed(from).sort((a, b) => a - b));
      assert.equal(state.hand(seat).length, 13);
      const expected = hand.hands[seat].filter((c) => !state.passed(seat).includes(c)).concat(state.received(seat));
      assert.deepEqual(state.hand(seat), expected.sort((a, b) => a - b));
      assert.deepEqual(state.dealtHand(seat), hand.hands[seat]);
    }
    assert.equal(state.currentPlayer, state.holderOf(TWO_CLUBS), 'the 2♣ leads');
    assert.deepEqual(state.legalActions(), [TWO_CLUBS]);
  }
});

test('no passing: the 2♣ leads right away', () => {
  const hand = vectors.hands.find((x) => x.passDir === 0);
  const state = new HeartsState({ hands: hand.hands, passDir: 0 });
  assert.equal(state.phase, 'play');
  assert.equal(state.currentPlayer, hand.hands.findIndex((cards) => cards.includes(TWO_CLUBS)));
  assert.deepEqual(state.legalActions(), [TWO_CLUBS]);
  assert.deepEqual(state.received(0), []);
});

test('clone is independent and replays the same way', () => {
  const hand = vectors.hands[5];
  const state = new HeartsState({ hands: hand.hands, passDir: hand.passDir });
  hand.actions.slice(0, 30).forEach((c) => state.apply(c));
  const copy = state.clone();
  const before = JSON.stringify([state.tricks, state.pointsTaken(), state.legalActions(), state.moves()]);
  hand.actions.slice(30).forEach((c) => copy.apply(c));
  assert.equal(JSON.stringify([state.tricks, state.pointsTaken(), state.legalActions(), state.moves()]), before);
  assert.deepEqual(copy.penalties(), hand.points);
  assert.deepEqual(copy.moves(), hand.actions);
});

test('the constructor checks the deal', () => {
  const hands = vectors.hands[0].hands;
  assert.throws(() => new HeartsState({ hands: hands.slice(0, 3), passDir: 0 }));
  assert.throws(() => new HeartsState({ hands, passDir: 4 }));
  const twice = hands.map((cards) => cards.slice());
  twice[1][0] = twice[0][0];
  assert.throws(() => new HeartsState({ hands: twice, passDir: 0 }), /dealt twice/);
  const short = hands.map((cards) => cards.slice());
  short[2].pop();
  assert.throws(() => new HeartsState({ hands: short, passDir: 0 }), /13 cards/);
});

test('deal is repeatable with a seed and gives 13 different cards to each seat', () => {
  const a = HeartsState.deal(makeRng(42), 2);
  const b = HeartsState.deal(makeRng(42), 2);
  assert.equal(a.passDir, 2);
  for (let seat = 0; seat < 4; seat++) {
    assert.deepEqual(a.hand(seat), b.hand(seat));
    assert.equal(a.hand(seat).length, 13);
  }
  assert.equal(new Set([0, 1, 2, 3].flatMap((s) => a.hand(s))).size, 52);
  const dirs = new Set(Array.from({ length: 40 }, (_, i) => HeartsState.deal(makeRng(i)).passDir));
  assert.deepEqual([...dirs].sort(), [0, 1, 2, 3]); // no passDir: a random direction
});

test('card helpers', () => {
  assert.equal(cardName(QUEEN_SPADES), 'Q♠');
  assert.equal(cardName(TWO_CLUBS), '2♣');
  assert.equal(cardName(34), '10♥');
  assert.equal(cardCode(34), 'TH');
  for (let card = 0; card < 52; card++) {
    assert.equal(parseCard(cardName(card)), card);
    assert.equal(parseCard(cardCode(card)), card);
    assert.equal(parseCard(cardCode(card).toLowerCase()), card);
  }
  assert.throws(() => parseCard('1♠'));
  assert.throws(() => parseCard('QX'));
  assert.equal([...Array(52).keys()].reduce((sum, c) => sum + cardPoints(c), 0), 26);
  assert.deepEqual([parseCard('2♥'), parseCard('A♠'), parseCard('3♣')].sort(compareForDisplay).map(cardName), ['3♣', 'A♠', '2♥']);
});

test('rng: repeatable floats in [0, 1) and a fair-looking shuffle', () => {
  const r1 = makeRng(123);
  const r2 = makeRng(123);
  const r3 = makeRng('123');
  let same = true;
  for (let i = 0; i < 1000; i++) {
    const x = r1();
    assert.ok(x >= 0 && x < 1);
    if (x !== r2()) same = false;
    r3();
  }
  assert.ok(same);
  const counts = new Array(52).fill(0);
  const rng = makeRng(9);
  for (let i = 0; i < 5200; i++) counts[shuffle([...Array(52).keys()], rng)[0]]++;
  assert.ok(Math.min(...counts) > 50 && Math.max(...counts) < 160, 'every card comes first about as often');
});

test('fuzz: 2000 random hands keep every invariant', () => {
  const rng = makeRng(2026);
  const bot = new RandomBot(rng);
  let moons = 0;
  for (let h = 0; h < 2000; h++) {
    const state = HeartsState.deal(rng, h % 4);
    const where = `fuzz hand ${h}`;
    const playedBy = [0, 0, 0, 0];
    while (!state.isTerminal()) {
      const seat = state.currentPlayer;
      const legal = state.legalActions();
      const hand = state.hand(seat);
      if (legal.length === 0) fail(where, 'no legal card');
      for (let k = 0; k < legal.length; k++) {
        if (!hand.includes(legal[k]) || (k > 0 && legal[k] <= legal[k - 1])) fail(where, 'legal cards must be in hand, ascending');
      }
      for (let s = 0; s < 4; s++) {
        const expected = state.phase === 'pass' ? 13 - state.passed(s).length : 13 - playedBy[s];
        if (state.hand(s).length !== expected || state.handSize(s) !== expected) fail(where, `seat ${s} has the wrong number of cards`);
      }
      if (state.phase === 'play') playedBy[seat]++;
      state.apply(bot.pick(state));
    }
    const tricks = state.tricks;
    if (tricks.length !== 13) fail(where, `${tricks.length} tricks`);
    const seen = new Set();
    let leader = tricks[0].leader;
    let total = 0;
    tricks.forEach((trick, t) => {
      if (trick.leader !== leader || trick.plays.length !== 4) fail(where, `trick ${t} has the wrong leader or size`);
      trick.plays.forEach((p, k) => {
        if (p.seat !== (leader + k) % 4) fail(where, 'play goes to seat + 1');
        seen.add(p.card);
      });
      const led = suit(trick.plays[0].card);
      const best = trick.plays.filter((p) => suit(p.card) === led).reduce((a, b) => (rank(b.card) > rank(a.card) ? b : a));
      if (trick.winner !== best.seat) fail(where, `trick ${t} has the wrong winner`);
      const points = trick.plays.reduce((sum, p) => sum + cardPoints(p.card), 0);
      if (trick.points !== points) fail(where, `trick ${t} has the wrong points`);
      total += points;
      leader = trick.winner;
    });
    if (tricks[0].plays[0].card !== TWO_CLUBS) fail(where, 'the first card must be the 2♣');
    if (seen.size !== 52) fail(where, 'every card is played exactly once');
    if (total !== 26) fail(where, 'the tricks hold 26 points');
    const taken = state.pointsTaken();
    if (taken.reduce((a, b) => a + b, 0) !== 26) fail(where, 'points taken add up to 26');
    const penalties = state.penalties();
    const sum = penalties.reduce((a, b) => a + b, 0);
    const shooter = state.moonShooter();
    if (shooter === null ? sum !== 26 : sum !== 78 || penalties[shooter] !== 0) fail(where, `scores ${penalties}`);
    if (shooter !== null) moons++;
    for (let s = 0; s < 4; s++) {
      if (state.passDir !== 0 && state.received(s).length !== 3) fail(where, 'each seat receives 3 cards');
      if (state.dealtHand(s).length !== 13) fail(where, 'each seat was dealt 13 cards');
    }
  }
  assert.ok(moons > 0, 'random hands sometimes end in a moon');
});
