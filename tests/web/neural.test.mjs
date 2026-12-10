// The browser's trained bots (website/js/bots: net.js, neural.js, registry.js) against the
// repo's Python bots: CopyBot (src/opponents/copy_bot.py) and SystemBBot (src/system_b.py).
// Vectors: tests/web/vectors/neural.json, made by .venv/bin/python -m scripts.export_web --vectors
// (Python's chances with the float32 weights saved in runs/<run>).
//
// The bots load from website/bots through the registry, like on the site. To check another
// export (for example a float32 one), point BOTS_DIR at its folder:
//   BOTS_DIR=/path/to/bots node --test tests/web/neural.test.mjs
// float32 weights must match Python exactly: the same most likely card every time, and chances
// within 1e-5. float16 weights (half the download) must pick the same card at least 99% of the time.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, statSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

import { HeartsState } from '../../website/js/game/engine.js';
import { makeRng } from '../../website/js/game/rng.js';
import { cardName } from '../../website/js/game/cards.js';
import { halfToFloat, decodeNet, numberCount, Net } from '../../website/js/bots/net.js';
import { SystemABot, SystemBBot, SPECIALISTS, maskedProbs, chooseFrom } from '../../website/js/bots/neural.js';
import { loadManifest, listBots, createBot } from '../../website/js/bots/registry.js';
import { CautiousBot, OpportunistBot, RandomBot } from '../../website/js/bots/rules.js';

const SITE_BOTS = fileURLToPath(new URL('../../website/bots/', import.meta.url));
const BOTS_DIR = path.resolve(process.env.BOTS_DIR || SITE_BOTS);
const vectors = JSON.parse(readFileSync(new URL('./vectors/neural.json', import.meta.url), 'utf8'));
const manifest = JSON.parse(readFileSync(path.join(BOTS_DIR, 'manifest.json'), 'utf8'));

// What each kind of weights must reach. probs: largest difference allowed in any chance.
// greedy, selector: share of decisions (with 2 or more choices) where JS picks what Python picks.
// (float16 rounds each weight to about 3 digits; the chances of the first exported bots moved
// by at most 4e-4. A real bug moves them by far more than 0.01.)
const LIMITS = {
  float32: { probs: 1e-5, greedy: 1, selector: 1 },
  float16: { probs: 0.01, greedy: 0.99, selector: 0.99 },
};

// In node the registry reads files through a loader instead of fetch
const readUrl = (url) => readFile(new URL(url));
await loadManifest(pathToFileURL(BOTS_DIR + path.sep).href, readUrl);

const percent = (part, whole) => `${((100 * part) / whole).toFixed(2)}%`;

// ---- net.js ----

test('halfToFloat decodes every float16 bit pattern', () => {
  const known = [
    [0x0000, 0], [0x8000, -0], [0x3c00, 1], [0xc000, -2], [0x3555, 0.333251953125],
    [0x7bff, 65504], [0xfbff, -65504], [0x0400, 2 ** -14], // the largest and the smallest normal numbers
    [0x0001, 2 ** -24], [0x8001, -(2 ** -24)], [0x03ff, 1023 * 2 ** -24], // subnormals
    [0x7c00, Infinity], [0xfc00, -Infinity],
  ];
  for (const [bits, value] of known) assert.ok(Object.is(halfToFloat(bits), value), `0x${bits.toString(16)}`);
  for (const bits of [0x7c01, 0x7e00, 0x7fff, 0xfc01, 0xffff]) assert.ok(Number.isNaN(halfToFloat(bits)));
  // All 65,536 patterns against node's own float16 reader
  if (typeof DataView.prototype.getFloat16 !== 'function') return;
  const view = new DataView(new ArrayBuffer(2));
  for (let bits = 0; bits < 65536; bits++) {
    view.setUint16(0, bits, true);
    const want = view.getFloat16(0, true);
    const got = halfToFloat(bits);
    if (!Object.is(got, want) && !(Number.isNaN(got) && Number.isNaN(want))) {
      assert.fail(`0x${bits.toString(16)}: ${got}, expected ${want}`);
    }
  }
});

// A small random network: its weights as plain numbers, row by row
function randomLayers(sizes, rng) {
  const layers = [];
  for (let k = 0; k + 1 < sizes.length; k++) {
    const w = Array.from({ length: sizes[k] * sizes[k + 1] }, () => 2 * rng() - 1);
    const b = Array.from({ length: sizes[k + 1] }, () => 2 * rng() - 1);
    layers.push({ w, b });
  }
  return layers;
}

// The weights file export_web.py would write for these layers
function fileBytes(layers, dtype) {
  const numbers = layers.flatMap(({ w, b }) => [...w, ...b]);
  const view = new DataView(new ArrayBuffer(numbers.length * (dtype === 'float16' ? 2 : 4)));
  numbers.forEach((v, k) => (dtype === 'float16' ? view.setFloat16(2 * k, v, true) : view.setFloat32(4 * k, v, true)));
  return view.buffer;
}

// The network's outputs, the slow and obvious way. round: how the file stores each weight.
function slowForward(layers, sizes, x, round) {
  let input = x;
  layers.forEach(({ w, b }, k) => {
    const out = [];
    for (let j = 0; j < sizes[k + 1]; j++) {
      let sum = round(b[j]);
      for (let i = 0; i < sizes[k]; i++) sum += input[i] * round(w[i * sizes[k + 1] + j]);
      out.push(k + 2 < sizes.length ? Math.tanh(sum) : sum);
    }
    input = out;
  });
  return input;
}

test('decodeNet reads weights files, and forward computes the network', () => {
  const rng = makeRng(11);
  const sizes = [7, 5, 4, 3];
  const layers = randomLayers(sizes, rng);
  const dtypes = typeof DataView.prototype.setFloat16 === 'function' ? ['float32', 'float16'] : ['float32'];
  for (const dtype of dtypes) {
    const bytes = fileBytes(layers, dtype);
    assert.equal(bytes.byteLength, numberCount(sizes) * (dtype === 'float16' ? 2 : 4));
    const net = decodeNet(bytes, sizes, dtype);
    assert.ok(net instanceof Net);
    assert.deepEqual([net.inputSize, net.outputSize, net.sizes], [7, 3, sizes]);
    // The same bytes inside a bigger buffer (like a node Buffer) give the same network
    const padded = new Uint8Array(bytes.byteLength + 8);
    padded.set(new Uint8Array(bytes), 3);
    const fromView = decodeNet(padded.subarray(3, 3 + bytes.byteLength), sizes, dtype);
    const round = dtype === 'float16' ? Math.f16round : Math.fround;
    for (let trial = 0; trial < 20; trial++) {
      // Sparse inputs, like our encodings: zeros are skipped, which must not change anything
      const x = Float32Array.from({ length: 7 }, () => (rng() < 0.5 ? 0 : 2 * rng() - 1));
      const want = slowForward(layers, sizes, x, round);
      const got = net.forward(x);
      assert.equal(got.length, 3);
      got.forEach((v, j) => assert.ok(Math.abs(v - want[j]) < 1e-12, `${dtype} output ${j}: ${v} vs ${want[j]}`));
      assert.deepEqual(fromView.forward(x), got);
    }
  }
  assert.throws(() => decodeNet(new ArrayBuffer(10), sizes, 'float32'), /bytes/);
  assert.throws(() => decodeNet(fileBytes(layers, 'float32'), sizes, 'float64'), /dtype/);
  assert.throws(() => decodeNet(fileBytes(layers, 'float32'), sizes, 'float32').forward(new Float32Array(6)), /inputs/);
});

// ---- neural.js: chances and choices ----

test('masked chances, the most likely choice, and sampling', () => {
  const probs = maskedProbs([1, 5, 2, 2, -1], [0, 2, 3]);
  const e = [Math.exp(1), Math.exp(2), Math.exp(2)];
  const total = e[0] + e[1] + e[2];
  [e[0] / total, 0, e[1] / total, e[2] / total, 0].forEach((p, k) => assert.ok(Math.abs(probs[k] - p) < 1e-15));
  assert.equal(chooseFrom(probs, [0, 2, 3], true), 2, 'ties go to the first choice, like numpy argmax');
  // Sampling walks the allowed choices in order
  const fixed = (r) => () => r;
  assert.equal(chooseFrom(probs, [0, 2, 3], false, fixed(0)), 0);
  assert.equal(chooseFrom(probs, [0, 2, 3], false, fixed(probs[0] + 1e-9)), 2);
  assert.equal(chooseFrom(probs, [0, 2, 3], false, fixed(probs[0] + probs[2] + 1e-9)), 3);
  assert.equal(chooseFrom(probs, [0, 2, 3], false, fixed(1 - 1e-12)), 3);
  // And picks each choice as often as its chance says
  const rng = makeRng(2);
  const counts = [0, 0, 0, 0, 0];
  const draws = 200000;
  for (let n = 0; n < draws; n++) counts[chooseFrom(probs, [0, 2, 3], false, rng)]++;
  counts.forEach((c, k) => assert.ok(Math.abs(c / draws - probs[k]) < 0.005, `choice ${k}: ${c / draws} vs ${probs[k]}`));
});

// ---- The exported bots ----

test('the manifest matches its weights files and the vectors', () => {
  assert.equal(manifest.version, 1);
  assert.ok(manifest.bots.length > 0, 'no trained bots');
  for (const bot of manifest.bots) {
    const wanted = bot.kind === 'A' ? ['policy'] : ['selector', ...SPECIALISTS];
    assert.deepEqual(Object.keys(bot.nets), wanted, bot.id);
    assert.ok([595, 1040].includes(bot.input), bot.id);
    for (const [name, net] of Object.entries(bot.nets)) {
      const width = bot.dtype === 'float32' ? 4 : 2;
      assert.equal(statSync(path.join(BOTS_DIR, net.file)).size, numberCount(net.layers) * width, `${bot.id} ${name}`);
      assert.equal(net.layers.at(-1), name === 'selector' ? SPECIALISTS.length : 52);
    }
  }
  const made = vectors.bots.map((bot) => `${bot.id} (${bot.run})`).sort();
  const exported = manifest.bots.map((bot) => `${bot.id} (${bot.run})`).sort();
  assert.deepEqual(made, exported, 'the vectors are for other bots: remake them with export_web.py --vectors');
});

test('the registry lists the trained bots first, then the rule bots, and makes new bots', async () => {
  const bots = listBots();
  assert.deepEqual(bots.map((b) => b.id), [...manifest.bots.map((b) => b.id), 'cautious', 'shooter', 'low', 'opportunist', 'random']);
  assert.deepEqual(bots.slice(-5).map((b) => b.name), ['Cautious', 'Shooter', 'Low', 'Opportunist', 'Random']);
  for (const bot of bots) {
    assert.ok(['A', 'B', 'rule'].includes(bot.kind) && bot.name, bot.id);
    assert.equal(typeof bot.description, 'string'); // may be empty for a trained bot (--description is optional)
    if (bot.kind === 'rule') assert.ok(bot.description, bot.id);
    assert.equal(typeof bot.stats, 'object');
  }
  for (const entry of manifest.bots) {
    const info = bots.find((b) => b.id === entry.id);
    assert.equal(info.kind, entry.kind);
    assert.deepEqual(info.stats, entry.stats);
    const one = await createBot(entry.id);
    const two = await createBot(entry.id, { greedy: false, rng: makeRng(1) });
    assert.notEqual(one, two, 'every call makes a new bot');
    assert.ok(one instanceof (entry.kind === 'A' ? SystemABot : SystemBBot));
    assert.equal(one.greedy, true);
    assert.equal(two.greedy, false);
    const shared = entry.kind === 'A' ? [one.net, two.net] : [one.selector, two.selector];
    assert.equal(shared[0], shared[1], 'seats share the downloaded weights');
  }
  assert.ok(await createBot('cautious') instanceof CautiousBot);
  assert.ok(await createBot('opportunist') instanceof OpportunistBot);
  assert.notEqual(await createBot('opportunist'), await createBot('opportunist'));
  assert.ok(await createBot('random', { rng: makeRng(4) }) instanceof RandomBot);
  await assert.rejects(createBot('nobody'), /unknown bot/);
});

// ---- The same decisions as Python ----

// After a pick: the thought must describe it, with chances only for legal cards
function checkThought(thought, card, legal, kind, passing) {
  assert.equal(thought.kind, kind);
  assert.equal(thought.card, card);
  assert.ok(legal.includes(card), `${cardName(card)} is not legal`);
  assert.ok(thought.probs instanceof Float32Array && thought.probs.length === 52);
  let total = 0;
  for (let c = 0; c < 52; c++) {
    if (!legal.includes(c)) assert.equal(thought.probs[c], 0);
    total += thought.probs[c];
  }
  assert.ok(Math.abs(total - 1) < 1e-5, `chances add up to ${total}`);
  if (kind !== 'B') return;
  assert.equal(thought.specialist, SPECIALISTS[thought.specialistIndex]);
  assert.ok((passing ? [0, 1] : [2, 3, 4]).includes(thought.specialistIndex));
  if (thought.selectorProbs === null) {
    assert.ok(thought.reused && passing, 'the selector is skipped only on passes 2 and 3');
    return;
  }
  assert.ok(thought.selectorProbs instanceof Float32Array && thought.selectorProbs.length === 5);
  (passing ? [2, 3, 4] : [0, 1]).forEach((k) => assert.equal(thought.selectorProbs[k], 0));
}

// Running totals for one kind of decision. nameOf: how to show a choice.
class Tally {
  constructor(nameOf) {
    this.nameOf = nameOf;
    this.decisions = 0; // with 2 or more choices (a single legal card proves nothing)
    this.single = 0; // with 1 choice
    this.agree = 0;
    this.maxDiff = 0;
    this.misses = []; // the disagreements, with how close Python's call was
  }

  // js: the JS chances (by choice id); py: Python's chances for `choices`, in the same order.
  // sameNetwork: false when the two chances come from different networks (only the picks count then)
  add(where, choices, js, jsPick, py, pyPick, sameNetwork = true) {
    if (sameNetwork) {
      choices.forEach((c, k) => {
        this.maxDiff = Math.max(this.maxDiff, Math.abs(js[c] - py[k]));
      });
    }
    if (choices.length < 2) {
      this.single++;
      assert.equal(jsPick, pyPick, where);
      return;
    }
    this.decisions++;
    if (jsPick === pyPick) {
      this.agree++;
      return;
    }
    const pyOf = (c) => py[choices.indexOf(c)];
    this.misses.push(`${where}: Python picks ${this.nameOf(pyPick)} (${pyOf(pyPick).toFixed(6)}), `
      + `JS ${this.nameOf(jsPick)} (Python gives it ${pyOf(jsPick).toFixed(6)}); gap in Python `
      + `${(pyOf(pyPick) - pyOf(jsPick)).toExponential(2)}, in JS ${(js[jsPick] - js[pyPick]).toExponential(2)}`);
  }

  rate() {
    return this.decisions ? this.agree / this.decisions : 1;
  }

  report(name) {
    return `${name}: ${this.agree} of ${this.decisions} decisions agree (${percent(this.agree, this.decisions)}), `
      + `plus ${this.single} with one choice; largest chance difference ${this.maxDiff.toExponential(2)}`;
  }
}

for (const summary of vectors.bots) {
  test(`${summary.id} (System ${summary.kind}, ${summary.run}) decides like the Python bot`, async (t) => {
    const entry = manifest.bots.find((bot) => bot.id === summary.id);
    assert.ok(entry, `${summary.id} is not in ${BOTS_DIR}/manifest.json`);
    const limits = LIMITS[entry.dtype];
    const bot = await createBot(summary.id, { greedy: true }); // one bot for all seats and hands, like in Python
    const card = new Tally(cardName); // the card network that made each move
    const selector = new Tally((k) => SPECIALISTS[k]); // B: the selector
    const others = new Tally(cardName); // B: the other specialists' views
    const whole = new Tally(cardName); // B, greedy hands: the whole bot's card (selector, then specialist)
    let hands = 0;

    for (const hand of vectors.hands.filter((h) => h.bot === summary.id)) {
      const state = new HeartsState({ hands: hand.hands, passDir: hand.passDir });
      let next = 0;
      hand.actions.forEach((action, i) => {
        const d = hand.decisions[next];
        if (d && d.i === i) {
          next++;
          const where = `hand ${hands} (pass ${hand.passDir}, ${hand.greedy ? 'greedy' : 'sampled'}) move ${i} seat ${d.seat}`;
          assert.equal(state.currentPlayer, d.seat, where);
          const legal = state.legalActions();
          assert.equal(legal.length, d.probs.length, where);
          const passing = state.phase === 'pass';
          if (hand.greedy) assert.equal(action, d.greedy, `${where}: the vectors' greedy hands play the greedy card`);
          const picked = bot.pick(state);
          const thought = bot.thought;
          checkThought(thought, picked, legal, summary.kind, passing);
          if (summary.kind === 'A') {
            card.add(where, legal, thought.probs, picked, d.probs, d.greedy);
          } else {
            if (d.sel === null) {
              assert.equal(thought.selectorProbs, null, `${where}: passes 2 and 3 reuse the first passer`);
              assert.equal(thought.specialistIndex, d.use, where);
            } else {
              assert.ok(thought.selectorProbs, `${where}: the selector must choose`);
              const allowed = passing ? [0, 1] : [2, 3, 4];
              selector.add(`${where} selector`, allowed, thought.selectorProbs, thought.specialistIndex,
                allowed.map((k) => d.sel[k]), d.selGreedy);
            }
            // The specialist Python used (sampled hands may have used a less likely one)
            const used = thought.specialistIndex === d.use ? thought : bot.askSpecialist(state, d.use);
            card.add(`${where} ${SPECIALISTS[d.use]}`, legal, used.probs, used.card, d.probs, d.greedy);
            for (const alt of d.alt) {
              const view = bot.askSpecialist(state, alt.k);
              others.add(`${where} ${SPECIALISTS[alt.k]}`, legal, view.probs, view.card, alt.probs, alt.greedy);
            }
            if (hand.greedy) {
              whole.add(`${where} whole bot`, legal, thought.probs, picked, d.probs, action, thought.specialistIndex === d.use);
            }
            bot.last[d.seat] = d.use; // keep the selector's memory in step with Python's
          }
        }
        state.apply(action);
      });
      assert.equal(next, hand.decisions.length);
      hands++;
    }
    assert.ok(hands >= 40, `${hands} hands`);

    const tallies = summary.kind === 'A'
      ? [['card network', card]]
      : [['selector', selector], ['specialist used', card], ['other specialists', others], ['whole bot, greedy hands', whole]];
    t.diagnostic(`${summary.id}: ${entry.dtype} weights from ${BOTS_DIR}`);
    for (const [name, tally] of tallies) {
      t.diagnostic(tally.report(name));
      for (const miss of tally.misses) t.diagnostic(`  ${miss}`);
    }
    for (const [name, tally] of tallies) {
      assert.ok(tally.maxDiff <= limits.probs, `${name}: chances differ by ${tally.maxDiff}`);
      const limit = tally === selector ? limits.selector : limits.greedy;
      assert.ok(tally.rate() >= limit, `${name}: only ${percent(tally.agree, tally.decisions)} agree`);
    }
    assert.ok(card.decisions > 1000, `${card.decisions} decisions`);
  });
}
