// 300 hands in node with mixed tables of trained and rule bots, made by the registry like on
// the site (website/bots, with its float16 weights): no errors, every move legal, and every
// hand scores 26 points (78 after a moon shot). It also reports how long each move takes.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { performance } from 'node:perf_hooks';

import { Match } from '../../website/js/game/match.js';
import { makeRng } from '../../website/js/game/rng.js';
import { cardName } from '../../website/js/game/cards.js';
import { SPECIALISTS } from '../../website/js/bots/neural.js';
import { loadManifest, listBots, createBot } from '../../website/js/bots/registry.js';

const HANDS = 300;
const TARGET = 50; // short games, so more tables get played

await loadManifest(new URL('../../website/bots/', import.meta.url).href, (url) => readFile(new URL(url)));

// Every way a seat can be filled: each trained bot greedy and sampled, and each rule bot
const VARIANTS = listBots().flatMap((bot) => (bot.kind === 'rule'
  ? [{ id: bot.id, kind: 'rule', label: bot.id }]
  : [true, false].map((greedy) => ({ id: bot.id, kind: bot.kind, greedy, label: `${bot.id} ${greedy ? 'greedy' : 'sampled'}` }))));
const B_BOTS = VARIANTS.filter((v) => v.kind === 'B');

// The 4 seats of game g: every third game seats System B in 2 to 4 seats at once
function chooseTable(g, rng) {
  const any = () => VARIANTS[Math.floor(rng() * VARIANTS.length)];
  const table = [any(), any(), any(), any()];
  if (g % 3 === 0 && B_BOTS.length) {
    const count = 2 + (g / 3) % 3;
    for (let seat = 0; seat < count; seat++) table[(seat + g) % 4] = B_BOTS[Math.floor(rng() * B_BOTS.length)];
  }
  return table;
}

// After a trained bot's pick: its thought must describe the move
function checkThought(thought, card, state, kind) {
  assert.equal(thought.kind, kind);
  assert.equal(thought.card, card);
  assert.ok(thought.probs[card] > 0, `${cardName(card)} had no chance`);
  let total = 0;
  for (let c = 0; c < 52; c++) {
    if (!state.isLegal(c)) assert.equal(thought.probs[c], 0, `illegal ${cardName(c)} has a chance`);
    total += thought.probs[c];
  }
  assert.ok(Math.abs(total - 1) < 1e-4, `chances add up to ${total}`);
  if (kind === 'B') {
    assert.equal(thought.specialist, SPECIALISTS[thought.specialistIndex]);
    const passing = state.phase === 'pass';
    assert.ok((passing ? [0, 1] : [2, 3, 4]).includes(thought.specialistIndex), thought.specialist);
    if (thought.selectorProbs === null) assert.ok(passing && thought.reused);
  }
}

test(`${HANDS} hands with mixed tables: legal moves and correct scores`, async (t) => {
  const rng = makeRng('smoke test');
  const time = { A: 0, B: 0, rule: 0 }; // milliseconds spent in pick, by kind of bot
  const moves = { A: 0, B: 0, rule: 0 };
  const handsBy = new Map(VARIANTS.map((v) => [v.label, 0])); // hands each variant played
  const specialists = new Map(SPECIALISTS.map((name) => [name, 0]));
  let hands = 0;
  let games = 0;
  let moons = 0;
  let manyB = 0; // hands with System B in 2 or more seats

  while (hands < HANDS) {
    const table = chooseTable(games, rng);
    const bots = await Promise.all(table.map((v) => createBot(v.id, { greedy: v.greedy, rng })));
    const match = new Match({ target: TARGET, rng });
    games++;
    while (!match.isOver() && hands < HANDS) {
      const state = match.startHand();
      while (!state.isTerminal()) {
        const seat = state.currentPlayer;
        const { kind } = table[seat];
        const start = performance.now();
        const card = bots[seat].pick(state);
        time[kind] += performance.now() - start;
        moves[kind]++;
        assert.ok(state.isLegal(card), `game ${games}, seat ${seat} (${table[seat].label}) picked illegal ${card}`);
        if (kind !== 'rule') checkThought(bots[seat].thought, card, state, kind);
        if (kind === 'B') specialists.set(bots[seat].thought.specialist, specialists.get(bots[seat].thought.specialist) + 1);
        state.apply(card);
      }
      assert.equal(state.pointsTaken().reduce((a, b) => a + b), 26);
      const result = match.finishHand();
      const total = result.penalties.reduce((a, b) => a + b);
      assert.equal(total, result.moonShooter === null ? 26 : 78, `hand ${hands}: ${result.penalties}`);
      if (result.moonShooter !== null) moons++;
      for (const v of new Set(table)) handsBy.set(v.label, handsBy.get(v.label) + 1);
      if (table.filter((v) => v.kind === 'B').length >= 2) manyB++;
      hands++;
    }
  }

  assert.equal(hands, HANDS);
  for (const [label, count] of handsBy) assert.ok(count > 0, `${label} never played`);
  if (B_BOTS.length) assert.ok(manyB >= 20, `only ${manyB} hands with System B in several seats`);
  const perMove = (kind) => (moves[kind] ? `${(time[kind] / moves[kind]).toFixed(3)} ms per move over ${moves[kind]} moves` : 'not played');
  t.diagnostic(`${hands} hands in ${games} games to ${TARGET} points; ${moons} moon shots; ${manyB} hands with System B in 2+ seats`);
  t.diagnostic(`System A: ${perMove('A')}`);
  t.diagnostic(`System B: ${perMove('B')}`);
  t.diagnostic(`rule bots: ${perMove('rule')}`);
  t.diagnostic(`hands per seat filler: ${[...handsBy].map(([label, n]) => `${label} ${n}`).join(', ')}`);
  t.diagnostic(`System B's moves by specialist: ${[...specialists].map(([name, n]) => `${name} ${n}`).join(', ')}`);
});
