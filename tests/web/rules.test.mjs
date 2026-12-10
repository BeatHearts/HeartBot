// The rule bots against the Python bots in src/opponents (vectors from scripts/web_vectors.py).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { HeartsState } from '../../website/js/game/engine.js';
import { makeRng } from '../../website/js/game/rng.js';
import {
  RandomBot, LowBot, CautiousBot, ShooterBot, OpportunistBot, danger,
} from '../../website/js/bots/rules.js';
import { cardName, parseCard } from '../../website/js/game/cards.js';

const vectors = JSON.parse(readFileSync(new URL('./vectors/rules.json', import.meta.url), 'utf8'));

test('the vectors cover every bot branch', () => {
  assert.deepEqual(vectors.picks, ['low', 'cautious', 'shooter', 'opportunist']);
  for (const [name, count] of Object.entries(vectors.cases)) assert.ok(count > 0, `no decision with: ${name}`);
  assert.ok(vectors.games.filter((g) => g.seats.filter((s) => s === 'opportunist').length >= 2).length > 50);
});

test('every rule bot picks exactly what the Python bot picks', () => {
  const low = new LowBot();
  const cautious = new CautiousBot();
  const shooter = new ShooterBot();
  let decisions = 0;
  vectors.games.forEach((game, g) => {
    const state = new HeartsState({ hands: game.hands, passDir: game.passDir });
    const opportunists = [0, 1, 2, 3].map(() => new OpportunistBot()); // one per seat, like Python
    game.actions.forEach((action, i) => {
      const where = `game ${g} (${game.seats}), move ${i}`;
      const [lowPick, cautiousPick, shooterPick, opportunistPick] = game.picks[i];
      const seat = state.currentPlayer;
      const check = (bot, wanted, name) => {
        const card = bot.pick(state);
        if (card !== wanted) assert.fail(`${where}: ${name} picked ${cardName(card)}, Python picked ${cardName(wanted)}`);
        assert.equal(bot.thought.kind, 'rule');
        assert.equal(bot.thought.card, card);
        assert.equal(typeof bot.thought.style, 'string');
      };
      check(low, lowPick, 'Low');
      check(cautious, cautiousPick, 'Cautious');
      check(shooter, shooterPick, 'Shooter');
      check(opportunists[seat], opportunistPick, 'Opportunist');
      const mover = game.seats[seat];
      if (mover !== 'random') assert.equal(action, game.picks[i][vectors.picks.indexOf(mover)], where);
      state.apply(action);
      decisions++;
    });
  });
  assert.ok(decisions > 20000, `${decisions} decisions`);
});

test('RandomBot plays legal cards, the same ones for the same seed', () => {
  const play = (seed) => {
    const bot = new RandomBot(makeRng(seed));
    const state = HeartsState.deal(makeRng(1), 1);
    while (!state.isTerminal()) {
      const card = bot.pick(state);
      assert.ok(state.legalActions().includes(card));
      assert.deepEqual(bot.thought, { kind: 'rule', card, style: 'a random legal card' });
      state.apply(card);
    }
    return state.moves();
  };
  assert.deepEqual(play(5), play(5));
  assert.notDeepEqual(play(5), play(6));
  assert.ok(new RandomBot().pick(HeartsState.deal(makeRng(2), 0)) === 0, 'the only legal first card is the 2♣');
});

test('danger order: Q♠, then K♠ and A♠, then hearts, then high cards', () => {
  const order = ['Q♠', 'A♠', 'K♠', 'A♥', '2♥', 'A♣', 'K♦', '2♣'].map(parseCard);
  for (let i = 1; i < order.length; i++) assert.ok(danger(order[i - 1]) > danger(order[i]));
});

test('a Shooter against three Cautious bots often takes the moon', () => {
  // Python measures 60 moons in 200 hands (tests/test_rule_bots.py says about 30%)
  const rng = makeRng(8);
  let moons = 0;
  for (let h = 0; h < 200; h++) {
    const state = HeartsState.deal(rng, h % 4);
    const bots = [new ShooterBot(), new CautiousBot(), new CautiousBot(), new CautiousBot()];
    while (!state.isTerminal()) state.apply(bots[state.currentPlayer].pick(state));
    if (state.moonShooter() === 0) moons++;
  }
  assert.ok(moons >= 30 && moons <= 100, `${moons} moons in 200 hands`);
});
