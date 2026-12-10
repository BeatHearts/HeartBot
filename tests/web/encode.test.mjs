// encode.js against src/envs/encoding.py (vectors from scripts/web_vectors.py).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { HeartsState } from '../../website/js/game/engine.js';
import {
  encode, HAND, PASSED, TAKEN, SMALL_SIZE, BIG_SIZE, CURRENT, MISSING, PLAYED_IN, PASS_STEP,
} from '../../website/js/game/encode.js';
import { makeRng } from '../../website/js/game/rng.js';
import { RandomBot } from '../../website/js/bots/rules.js';

const vectors = JSON.parse(readFileSync(new URL('./vectors/encode.json', import.meta.url), 'utf8'));

// The dense 1,040 numbers of one step
function expected(step) {
  const x = new Float32Array(BIG_SIZE);
  for (const i of step.ones) x[i] = 1;
  for (const [i, v] of step.values) x[i] = v;
  return x;
}

function compare(actual, wanted, size, where) {
  assert.equal(actual.length, size, `${where}: size`);
  for (let i = 0; i < size; i++) {
    if (Math.abs(actual[i] - wanted[i]) > 1e-6) {
      assert.fail(`${where}: number ${i} is ${actual[i]}, expected ${wanted[i]}`);
    }
  }
}

test('matches encoding.py (small and big) at every decision point', () => {
  let decisions = 0;
  let exact = 0;
  vectors.hands.forEach((hand, h) => {
    const state = new HeartsState({ hands: hand.hands, passDir: hand.passDir });
    hand.steps.forEach((step, i) => {
      const where = `hand ${h} (pass ${hand.passDir}), move ${i}`;
      assert.equal(state.currentPlayer, step.player, where);
      const wanted = expected(step);
      const small = encode(state, step.player);
      const big = encode(state, step.player, true);
      assert.ok(small instanceof Float32Array && big instanceof Float32Array);
      compare(small, wanted, SMALL_SIZE, `${where} small`);
      compare(big, wanted, BIG_SIZE, `${where} big`);
      if (big.every((v, k) => v === Math.fround(wanted[k]))) exact++;
      state.apply(hand.actions[i]);
      decisions++;
    });
  });
  assert.equal(decisions, vectors.decisions);
  assert.ok(vectors.hands.length >= 60 && decisions > 3000, `${vectors.hands.length} hands, ${decisions} decisions`);
  assert.equal(exact, decisions, 'every number is the same float32 as in Python');
});

test('only the player about to move can be encoded', () => {
  const state = HeartsState.deal(makeRng(3), 1);
  assert.throws(() => encode(state, 1), /about to move/);
  assert.equal(encode(state, 0).length, SMALL_SIZE);
  assert.equal(encode(state, 0, true).length, BIG_SIZE);
});

test('block offsets that bots use', () => {
  assert.deepEqual([HAND, PASSED, CURRENT, TAKEN, MISSING, SMALL_SIZE, PLAYED_IN, PASS_STEP, BIG_SIZE],
    [0, 58, 370, 526, 583, 595, 595, 1037, 1040]);
});

test('random hands: the small encoding is the start of the big one, and the hand block is the hand', () => {
  const rng = makeRng(77);
  const bot = new RandomBot(rng);
  for (let h = 0; h < 100; h++) {
    const state = HeartsState.deal(rng, h % 4);
    while (!state.isTerminal()) {
      const seat = state.currentPlayer;
      const small = encode(state, seat);
      const big = encode(state, seat, true);
      assert.deepEqual(big.subarray(0, SMALL_SIZE), small);
      const hand = [];
      small.subarray(HAND, HAND + 52).forEach((v, card) => v && hand.push(card));
      assert.deepEqual(hand, state.hand(seat));
      state.apply(bot.pick(state));
    }
  }
});
