// The game loop. One Session plays one game with Match: deal, pass, play tricks, score, repeat.
// The same loop runs the demo on the home page (four bots, every hand face down) and your
// games (seat 0 waits for you). It can be stopped at any await, and paused (a hidden tab, an
// open menu or sheet).

import { Match } from '../game/match.js';
import { HeartsState } from '../game/engine.js';
import { makeRng } from '../game/rng.js';
import { QUEEN_SPADES, cardLongName } from '../game/cards.js';
import { CANCELLED } from './hand.js';
import { SPEEDS } from './store.js';
import { passPrompt, playSpoken, trickSpoken, turnSpoken, plural } from './narrate.js';

export const STOP = Symbol('stop');
const FAILED = Symbol('failed'); // a bot couldn't be loaded
export const PASS_CYCLE = [1, 3, 2, 0]; // left, right, across, keep
// The demo starts on the hand without passing, so the first card is played sooner
export const DEMO_PASS_CYCLE = [0, 1, 3, 2];
const RECEIVED_MS = 2500; // how long the cards you got stay face up in the middle (a tap moves on)

// What a bot remembers during a hand: System B's last specialist per seat, the Opportunist's plan
export function memoryOf(bot) {
  if (!bot) return null;
  if (Array.isArray(bot.last)) return { last: bot.last.slice() };
  if (typeof bot.shooting === 'boolean') return { shooting: bot.shooting };
  return null;
}

export function restoreMemory(bot, memory) {
  if (!bot || !memory) return;
  if (Array.isArray(memory.last) && Array.isArray(bot.last)) bot.last = memory.last.slice(0, 4);
  if (typeof memory.shooting === 'boolean' && typeof bot.shooting === 'boolean') bot.shooting = memory.shooting;
}

// Rebuilds a Match from a saved game (see Session.snapshot). Throws if the save doesn't fit.
export function restoreMatch(g) {
  const m = new Match({ target: g.target, passCycle: PASS_CYCLE });
  m.scores = g.scores.slice();
  m.history = Array.isArray(g.history) ? g.history : [];
  m.handIndex = g.handIndex;
  if (g.hand) {
    const st = new HeartsState({ hands: g.hand.dealt, passDir: g.hand.passDir });
    for (const card of g.hand.moves) st.apply(card);
    m.state = st;
    m._handOpen = true; // a hand in progress (Match keeps this flag to itself)
  }
  return m;
}

export class Session {
  // view: TableView. makers: per seat, a function that makes that seat's bot (a promise, as a
  // trained bot may still be downloading; null if it can't load), or null for your seat. A
  // bot is only waited for when it has to act. memory: what each bot remembered (a resumed
  // game). names: 4 display names. human: you sit in seat 0. hooks: save(snapshot),
  // record(result), scorepad(info) -> 'next' | 'again' | 'change', turn(kind), turnEnd(),
  // sound(name), buzz(pattern), announce(text), waitBot(seat, on), restart() (the demo: start
  // afresh after this hand)
  constructor({ view, makers, memory = null, names, lineup, target = 100, seed, human, settings, match, hooks = {} }) {
    this.view = view;
    this.makers = makers;
    this.memory = memory;
    this.bots = [null, null, null, null];
    this.botLoads = [null, null, null, null];
    this.names = names;
    this.lineup = lineup;
    this.seed = seed;
    this.human = human;
    this.settings = settings;
    this.hooks = hooks;
    this.passCycle = human ? PASS_CYCLE : DEMO_PASS_CYCLE;
    this.match = match || new Match({ target, passCycle: this.passCycle });
    this.games = 0; // demo games played (for fresh deals after each game)
    this.stopped = false;
    this.paused = false;
    this.stoppers = new Set();
    this.unpause = [];
    this.waiting = null; // 'play' | 'pass' | 'dialog' while it waits for you
    this.chimed = false; // the chime for your first turn of a hand
  }

  get state() { return this.match.state; }

  get pace() {
    return SPEEDS[this.settings.speed] || SPEEDS.normal;
  }

  // ---- Stopping and pausing ----

  guard(promise) {
    if (this.stopped) return Promise.reject(STOP);
    return new Promise((resolve, reject) => {
      this.stoppers.add(reject);
      promise.then((v) => {
        this.stoppers.delete(reject);
        if (this.stopped) reject(STOP);
        else resolve(v);
      }, (e) => {
        this.stoppers.delete(reject);
        reject(this.stopped ? STOP : e);
      });
    });
  }

  wait(ms) {
    return this.guard(new Promise((r) => setTimeout(r, ms)));
  }

  gate() {
    if (!this.paused) return Promise.resolve();
    return this.guard(new Promise((r) => this.unpause.push(r)));
  }

  pause(on) {
    if (this.paused === on) return;
    this.paused = on;
    if (!on) {
      const list = this.unpause;
      this.unpause = [];
      setTimeout(() => list.forEach((r) => r()), 120);
    }
  }

  stop() {
    if (this.stopped) return;
    this.stopped = true;
    for (const reject of this.stoppers) reject(STOP);
    this.stoppers.clear();
    this.view.hand.setEarly(false);
    this.view.hand.cancel();
    this.view.stopAll();
    this.waiting = null;
  }

  // ---- Saving ----

  snapshot() {
    const m = this.match;
    const st = m.state;
    return {
      v: 1,
      lineup: this.lineup.slice(),
      target: m.target,
      seed: this.seed,
      scores: m.scores.slice(),
      history: m.history,
      handIndex: m.handIndex,
      hand: m._handOpen && st ? { dealt: [0, 1, 2, 3].map((s) => st.dealtHand(s)), passDir: st.passDir, moves: st.moves() } : null,
      memory: this.bots.map((b, s) => (b ? memoryOf(b) : this.memory?.[s] || null)),
    };
  }

  // The bot of a seat. Waits (and says so on the table) only while its weights download.
  async botFor(seat) {
    if (this.bots[seat]) return this.bots[seat];
    if (!this.botLoads[seat]) this.botLoads[seat] = Promise.resolve().then(() => this.makers[seat]?.() ?? null);
    // A bot that is ready arrives within a few ms; only a real wait shows on the table
    const shown = setTimeout(() => this.hooks.waitBot?.(seat, true), 150);
    let bot;
    try {
      bot = await this.guard(this.botLoads[seat]);
    } catch (e) {
      if (e === STOP) throw e;
      console.error(e);
      bot = null;
    } finally {
      clearTimeout(shown);
      this.hooks.waitBot?.(seat, false);
    }
    if (!bot) {
      this.botLoads[seat] = null; // the next game tries again
      throw FAILED;
    }
    restoreMemory(bot, this.memory?.[seat]);
    this.bots[seat] = bot;
    return bot;
  }

  save() {
    if (this.human) this.hooks.save?.(this.snapshot());
  }

  say(text) { this.hooks.announce?.(text); }
  sound(name, opts) { this.hooks.sound?.(name, opts); }
  buzz(pattern) { if (this.human) this.hooks.buzz?.(pattern); }
  nameOf(s) { return this.names[s]; }

  // ---- The game ----

  // Plays until the game ends. Resolves with 'again' or 'change' (your choice at game over),
  // 'stopped', or 'failed' (the bots couldn't load).
  async run() {
    try {
      for (;;) {
        await this.gate();
        const m = this.match;
        if (!m._handOpen) {
          m.rng = makeRng(`${this.seed}:${this.games}:${m.handIndex}`);
          m.startHand();
          this.save();
          await this.dealHand();
        } else {
          this.view.sync(this.state, m.scores);
        }
        this.chimed = this.state.numCardsPlayed > 0;
        await this.playHand();
        const result = m.finishHand();
        const choice = await this.handOver(result);
        if (choice !== 'next') return choice;
      }
    } catch (e) {
      if (e === STOP || e === CANCELLED) return 'stopped';
      if (e === FAILED) return 'failed';
      throw e;
    }
  }

  async dealHand() {
    const st = this.state;
    this.view.setActive(-1);
    this.view.setTotals(this.match.scores);
    this.sound('shuffle');
    await this.guard(this.view.deal(st));
  }

  async playHand() {
    const st = this.state;
    if (st.phase === 'pass') await this.passing();
    else if (st.numCardsPlayed === 0 && this.human) {
      this.view.caption('No passing this hand', 1100);
      this.say('No passing this hand.');
      await this.wait(this.pace === SPEEDS.instant ? 0 : 1000);
    }
    // While the bots play you may pick your next card early: it lifts, and one more tap plays it
    this.view.hand.setEarly(this.human);
    while (!st.isTerminal()) {
      await this.gate();
      await this.turn();
    }
    this.view.hand.setEarly(false);
  }

  // Everyone picks 3 cards; then all twelve change hands in one movement
  async passing() {
    const st = this.state;
    const dir = st.passDir;
    const gets = dir; // the seat that gets your cards
    const gives = (4 - dir) % 4; // the seat that passes to you
    let mine = null;
    if (this.human && st.currentPlayer === 0) {
      const text = passPrompt(dir);
      this.view.prompt(text, { button: false });
      this.view.onPass = () => this.view.hand.confirmPass();
      this.say(`Pick 3 cards to pass ${['', 'left', 'across', 'right'][dir]}, to ${this.nameOf(gets)}.`);
      this.waiting = 'pass';
      this.hooks.turn?.('pass');
      let cards;
      try {
        cards = await this.guard(this.view.hand.askPass(st, (picks) => this.view.prompt(text, { button: picks.length === 3 })));
      } finally {
        this.waiting = null;
        this.hooks.turnEnd?.();
        this.view.prompt(null);
      }
      for (const card of cards) st.apply(card);
      this.save();
      mine = cards;
    }
    // The bots pick together, at once (a bot still downloading is waited for)
    while (st.phase === 'pass') {
      await this.gate();
      const seat = st.currentPlayer;
      const bot = await this.botFor(seat);
      while (st.phase === 'pass' && st.currentPlayer === seat) st.apply(bot.pick(st));
    }
    this.save();
    this.view.setActive(-1);
    const senders = this.human ? [1, 2, 3] : [0, 1, 2, 3];
    const received = await this.guard(this.view.exchange(st, dir, senders, mine));
    if (this.human && received.length) {
      const giver = this.nameOf(gives);
      this.view.caption(`From ${giver}`, 0);
      this.say(`You got the ${received.map(cardLongName).join(', the ')} from ${giver}.`);
      await this.guard(this.view.pauseFor(this.pace === SPEEDS.instant ? 0 : RECEIVED_MS));
      this.view.caption(null);
      await this.guard(this.view.takeReceived(st));
    }
  }

  async turn() {
    const st = this.state;
    const seat = st.currentPlayer;
    const lead = st.numCardsPlayed % 4 === 0;
    let card;
    const yours = seat === 0 && this.human;
    if (yours) {
      const first = st.numTricksDone === 0;
      this.view.setActive(0);
      if (first) this.view.caption('Your turn', 0);
      if (!this.chimed) {
        this.chimed = true;
        this.sound('chime');
      }
      this.say(turnSpoken(st));
      this.waiting = 'play';
      this.hooks.turn?.('play');
      try {
        card = await this.guard(this.view.hand.askPlay(st));
      } finally {
        this.waiting = null;
        this.hooks.turnEnd?.();
        if (first) this.view.caption(null);
      }
      this.buzz(10);
    } else {
      // The brass ring breathes while the bot chooses, and stops the moment it plays
      this.view.setActive(seat, true);
      const bot = await this.botFor(seat);
      const started = performance.now();
      card = bot.pick(st);
      // The opening 2♣ is forced: no pause for thought
      const think = st.numCardsPlayed === 0 ? 0 : this.pace.think;
      await this.wait(Math.max(0, think - (performance.now() - started)));
      this.view.setActive(seat, false);
    }
    const wasBroken = st.heartsBroken;
    st.apply(card);
    this.save();
    await this.guard(this.view.play(seat, card, { fromHand: yours, speed: yours ? 280 : this.pace.fly }));
    this.say(playSpoken(this.nameOf(seat), card, lead));
    if (!wasBroken && st.heartsBroken && st.numCardsPlayed % 4 !== 0) {
      this.view.caption(card === QUEEN_SPADES ? 'The Q♠ broke hearts' : 'Hearts broken', 1600);
      this.say(card === QUEEN_SPADES ? 'The queen of spades broke hearts.' : 'Hearts are broken.');
    }
    if (st.numCardsPlayed % 4 === 0) await this.endTrick(!wasBroken && st.heartsBroken ? card : null);
  }

  async endTrick(breaker) {
    await this.gate(); // the last trick may be on show
    const st = this.state;
    const trick = st.lastCompletedTrick();
    const w = trick.winner;
    const queen = trick.plays.some((p) => p.card === QUEEN_SPADES);
    this.view.setActive(-1);
    this.view.markWinner(w);
    await this.wait(this.pace === SPEEDS.instant ? 0 : Math.max(350, this.pace.trick));
    const you = w === 0 && this.human;
    if (queen) {
      this.view.caption(`${this.nameOf(w)} ${you ? 'take' : 'takes'} the Q♠ · +${trick.points}`, 1600);
      if (you) {
        this.sound('thump');
        this.buzz([16, 40, 16]);
      }
    } else if (breaker !== null && st.numCardsPlayed < 52) {
      this.view.caption(breaker === QUEEN_SPADES ? 'The Q♠ broke hearts' : 'Hearts broken', 1400);
    }
    await this.guard(this.view.sweep(trick));
    this.view.addCaptured(w, trick.plays.map((p) => p.card));
    this.say(trickSpoken(this.nameOf(w), trick.points, queen));
  }

  async handOver(result) {
    const m = this.match;
    this.save();
    this.view.setActive(-1);
    const moon = result.moonShooter;
    if (moon !== null) {
      const who = this.nameOf(moon);
      const line = `${who} shot\u00a0the\u00a0moon: everyone else\u00a0+26`; // no-break spaces keep the halves whole
      this.view.caption(line, 2600);
      this.say(`${line}.`);
      await this.guard(this.view.moon(moon));
    }
    this.sound('chime');
    this.view.setTotals(m.scores);
    if (!this.human) {
      await this.wait(this.pace === SPEEDS.instant ? 0 : 1500);
      if (this.hooks.restart?.()) return 'restart';
      if (result.gameOver) {
        await this.wait(this.pace === SPEEDS.instant ? 0 : 1200);
        this.games++;
        this.match = new Match({ target: m.target, passCycle: this.passCycle });
        this.view.setTotals(this.match.scores);
      }
      return 'next';
    }
    this.hooks.record?.(result);
    const nextDir = m.passDirFor(m.handIndex);
    const you = result.penalties[0];
    let title = you === 0 ? 'Clean hand' : `You took ${plural(you, 'point')}`;
    if (moon === 0) title = 'You shot the moon';
    else if (moon !== null) title = `${this.nameOf(moon)} shot the moon`;
    if (result.gameOver) {
      const winners = result.winners;
      if (winners.includes(0)) title = winners.length === 1 ? 'You win' : 'You tie for the win';
      else {
        const names = winners.map((s) => this.nameOf(s));
        title = names.length === 1 ? `${names[0]} wins` : `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]} tie`;
      }
    }
    this.say(`Hand over. You took ${plural(you, 'point')}; ${m.scores[0]} in total.`);
    this.waiting = 'dialog';
    const choice = await this.guard(this.hooks.scorepad({
      title,
      handNo: m.handIndex,
      history: m.history.map((h) => h.penalties),
      moons: m.history.map((h) => h.moonShooter),
      totals: m.scores.slice(),
      names: this.names.slice(),
      target: m.target,
      nextDir,
      gameOver: result.gameOver,
      winners: result.winners,
    }));
    this.waiting = null;
    if (!result.gameOver) return 'next';
    return choice;
  }
}
