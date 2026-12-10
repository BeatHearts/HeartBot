// The trained bots, playing exactly like the repo's Python bots:
//   SystemABot = CopyBot (src/opponents/copy_bot.py): one network passes and plays every card.
//   SystemBBot = SystemBBot (src/system_b.py): a selector network picks one of 5 specialist
//   networks for each move, and that specialist picks the card.
//
// A network's chances: its outputs for the illegal choices become -infinity, then a softmax.
// greedy = true: the most likely choice (the first one on ties, like numpy's argmax).
// greedy = false: a random choice with those chances, like in training.
//
// Both bots have pick(state) -> card id. After every pick, bot.thought is
//   {kind: 'A' | 'B', card, probs: Float32Array(52), the chance of each card (0 if illegal)}
// and for System B also {specialist, specialistIndex, selectorProbs, reused} (see SystemBBot).
// Use one bot per seat, so each seat's thought stays its own. Ask a bot only when it is its
// seat's turn (it reads state.currentPlayer).

import { NUM_CARDS } from '../game/cards.js';
import { encode, HAND, PASSED, SMALL_SIZE, BIG_SIZE } from '../game/encode.js';
import { makeRng, randomSeed } from '../game/rng.js';

// System B's specialists, in the order of the selector's outputs
export const SPECIALISTS = ['normal_passer', 'moon_passer', 'normal_player', 'shooter', 'blocker'];
const PASSERS = [0, 1]; // the selector's choices while passing
const PLAYERS = [2, 3, 4]; // and while playing

// A network uses the big encoding (1,040 numbers) when it has that many inputs or more
// (the selector has 5 more), like encoder_for in src/envs/encoding.py
function usesBig(net) {
  return net.inputSize >= BIG_SIZE;
}

function checkCardNet(net, what) {
  if (!net || typeof net.forward !== 'function') throw new Error(`${what}: missing network`);
  if (net.inputSize !== SMALL_SIZE && net.inputSize !== BIG_SIZE) {
    throw new Error(`${what}: needs ${SMALL_SIZE} or ${BIG_SIZE} inputs, not ${net.inputSize}`);
  }
  if (net.outputSize !== NUM_CARDS) throw new Error(`${what}: needs ${NUM_CARDS} outputs, not ${net.outputSize}`);
}

// The chance of each choice: a softmax over the allowed ones (ascending), 0 for the rest
export function maskedProbs(logits, allowed) {
  const probs = new Float64Array(logits.length);
  let max = -Infinity;
  for (const a of allowed) if (logits[a] > max) max = logits[a];
  let total = 0;
  for (const a of allowed) {
    probs[a] = Math.exp(logits[a] - max);
    total += probs[a];
  }
  for (const a of allowed) probs[a] /= total;
  return probs;
}

// The most likely allowed choice (the first on ties), or a random one with these chances
export function chooseFrom(probs, allowed, greedy, rng) {
  if (greedy) {
    let best = allowed[0];
    for (const a of allowed) if (probs[a] > probs[best]) best = a;
    return best;
  }
  let r = rng();
  for (const a of allowed) {
    r -= probs[a];
    if (r < 0) return a;
  }
  // Rounding left a tiny bit over: take the last allowed choice that has a chance
  for (let k = allowed.length - 1; k >= 0; k--) if (probs[allowed[k]] > 0) return allowed[k];
  return allowed[allowed.length - 1];
}

// A card network's chances for the seat about to move, and its pick
function pickCard(net, x, legal, greedy, rng) {
  const probs = maskedProbs(net.forward(x), legal);
  return { card: chooseFrom(probs, legal, greedy, rng), probs: Float32Array.from(probs) };
}

export class SystemABot {
  // net: a Net with 595 or 1,040 inputs and 52 outputs (net.js).
  // rng: () => float in [0, 1), used only when greedy is false.
  constructor({ net, greedy = true, rng } = {}) {
    checkCardNet(net, 'System A');
    this.net = net;
    this.greedy = greedy;
    this.rng = rng || makeRng(randomSeed());
    this.big = usesBig(net);
    this.thought = null;
  }

  pick(state) {
    const seat = state.currentPlayer; // it's this bot's turn, so this is its seat
    const legal = state.legalActions();
    const { card, probs } = pickCard(this.net, encode(state, seat, this.big), legal, this.greedy, this.rng);
    this.thought = { kind: 'A', card, probs };
    return card;
  }
}

export class SystemBBot {
  // selector: a Net with 600 or 1,045 inputs (the encoding plus 5) and 5 outputs.
  // specialists: 5 card networks in the order of SPECIALISTS, or an object {normal_passer: net, ...}.
  // greedy applies to the selector and the specialists, like SystemBBot.from_run.
  //
  // thought, after each pick: {kind: 'B', card, probs (the specialist's chances),
  //   specialist: its name, specialistIndex: its index in SPECIALISTS,
  //   selectorProbs: Float32Array(5), the selector's chances (0 for specialists not allowed now),
  //     or null when the selector was not asked (passes 2 and 3 keep the passer of pass 1),
  //   reused: true in that case}
  constructor({ selector, specialists, greedy = true, rng } = {}) {
    const list = Array.isArray(specialists) ? specialists : SPECIALISTS.map((name) => specialists?.[name]);
    if (list.length !== SPECIALISTS.length) throw new Error(`System B needs ${SPECIALISTS.length} specialists`);
    list.forEach((net, k) => checkCardNet(net, `System B ${SPECIALISTS[k]}`));
    if (!selector || typeof selector.forward !== 'function') throw new Error('System B: missing selector');
    this.selectorBig = usesBig(selector);
    const wanted = (this.selectorBig ? BIG_SIZE : SMALL_SIZE) + SPECIALISTS.length;
    if (selector.inputSize !== wanted) throw new Error(`System B selector: needs ${wanted} inputs, not ${selector.inputSize}`);
    if (selector.outputSize !== SPECIALISTS.length) throw new Error(`System B selector: needs ${SPECIALISTS.length} outputs`);
    this.selector = selector;
    this.specialists = list;
    this.greedy = greedy;
    this.rng = rng || makeRng(randomSeed());
    // Per seat: the selector's last choice in this hand (an index into SPECIALISTS), or null.
    // It is cleared at the seat's first move of every hand. A UI that takes moves back should
    // make new bots, since this memory only moves forward.
    this.last = [null, null, null, null];
    this.thought = null;
  }

  // What specialist `index` (into SPECIALISTS) would do now, for the seat about to move:
  // {card: its most likely card, probs: Float32Array(52)}. Changes neither memory nor thought,
  // so the UI can show the other specialists' views.
  askSpecialist(state, index) {
    const net = this.specialists[index];
    if (!net) throw new Error(`no specialist ${index}`);
    const x = encode(state, state.currentPlayer, usesBig(net));
    return pickCard(net, x, state.legalActions(), true, this.rng);
  }

  // Which specialist makes this move (an index into SPECIALISTS), like SystemBBot.choose in Python.
  // Returns the choice, the selector's chances (null if it was not asked) and the encoding it used.
  _choose(state, seat) {
    const numbers = encode(state, seat, this.selectorBig); // the first 595 numbers are the same in both sizes
    let held = 0;
    let passed = 0;
    for (let k = 0; k < NUM_CARDS; k++) {
      held += numbers[HAND + k];
      passed += numbers[PASSED + k];
    }
    if (held === 13 && passed === 0) this.last[seat] = null; // the seat's first move of a new hand
    const passing = state.phase === 'pass';
    if (passing && this.last[seat] !== null) {
      return { choice: this.last[seat], selectorProbs: null, numbers }; // passes 2 and 3: the passer of pass 1
    }
    // The selector sees the encoding plus a marker of its last choice in this hand (all zeros if none)
    const input = new Float32Array(numbers.length + SPECIALISTS.length);
    input.set(numbers);
    if (this.last[seat] !== null) input[numbers.length + this.last[seat]] = 1;
    const allowed = passing ? PASSERS : PLAYERS;
    const probs = maskedProbs(this.selector.forward(input), allowed);
    const choice = chooseFrom(probs, allowed, this.greedy, this.rng);
    this.last[seat] = choice;
    return { choice, selectorProbs: Float32Array.from(probs), numbers };
  }

  pick(state) {
    const seat = state.currentPlayer;
    const { choice, selectorProbs, numbers } = this._choose(state, seat);
    const net = this.specialists[choice];
    const big = usesBig(net);
    const x = big === this.selectorBig ? numbers : encode(state, seat, big); // each network gets its own size
    const { card, probs } = pickCard(net, x, state.legalActions(), this.greedy, this.rng);
    this.thought = {
      kind: 'B',
      card,
      probs,
      specialist: SPECIALISTS[choice],
      specialistIndex: choice,
      selectorProbs,
      reused: selectorProbs === null,
    };
    return card;
  }
}
