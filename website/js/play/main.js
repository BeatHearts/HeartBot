// The home page is the table. It opens with four bots playing a demo hand; the start sheet
// picks your opponents and deals you in. This file wires the pieces together: loading the
// bots, the demo, sitting down and resuming, the menu and settings, hints, the last trick,
// keys, pausing, and the test hooks (?debug=1).

import { SPRITE, cardSVG } from '../ui/card-art.js';
import { BRAND_MARK, ICONS, markOf, tintOf, avatarHTML, nameParts, keepTag } from '../ui/art.js';
import { randomSeed, makeRng } from '../game/rng.js';
import { parseCard, cardName } from '../game/cards.js';
import { TableView } from './table.js';
import { Session, restoreMatch } from './game.js';
import * as store from './store.js';
import { loadList, allBots, botById, ensureBot, makeBot, isTrained, loadState, loadProgress, preload, onBotLoad, sizeOf, openedFromFile } from './loader.js';
import { initFlights, setMotion, pauseFlights } from './anim.js';
import { sound, setMuted, isMuted, setQuiet } from './sound.js';
import { openMenu, openScorepad, choose, StartSheet, sheetOpen, topSheet, onSheetsChange, openModal } from './sheets.js';
import { reasonLong, plural } from './narrate.js';
import { XINXIN, esc, megabytes } from '../pages/data.js';

const $ = (sel) => document.querySelector(sel);

const FAIR = 'Bots see only their own cards and the cards played, like you.';

// ---- Page setup ----

document.body.insertAdjacentHTML('afterbegin', SPRITE);
document.querySelectorAll('[data-brand-mark]').forEach((el) => { el.innerHTML = BRAND_MARK; });
document.querySelectorAll('[data-icon]').forEach((el) => { el.insertAdjacentHTML('afterbegin', ICONS[el.dataset.icon] || ''); });

const params = new URLSearchParams(location.search);
const debug = params.get('debug') === '1';
const rawSeed = params.has('seed') && params.get('seed') !== '' ? params.get('seed') : null;
const urlSeed = rawSeed === null ? null : Number.isFinite(Number(rawSeed)) ? Number(rawSeed) >>> 0 : rawSeed;

const settings = store.loadSettings();
const setup = store.loadSetup();
let stats = store.loadStats();
let saved = store.loadGame();

// ?left=&across=&right= fill the seats (the Bots page links here with ?left=<id>)
const urlLineup = [params.get('left'), params.get('across'), params.get('right')];
const hasUrlLineup = urlLineup.some(Boolean);
if (hasUrlLineup) {
  for (const key of ['left', 'across', 'right']) params.delete(key);
  const query = params.toString();
  history.replaceState(history.state, '', location.pathname + (query ? `?${query}` : '') + location.hash);
}

const reduceQuery = matchMedia('(prefers-reduced-motion: reduce)');
const motionFor = () => (settings.speed === 'instant' ? 'off' : reduceQuery.matches ? 'reduced' : 'full');
initFlights($('.flights'));
setMotion(motionFor());
reduceQuery.addEventListener?.('change', () => setMotion(motionFor()));

const announcer = $('#announcer');
let lastSaid = '';
function announce(text) {
  if (!text || text === lastSaid) return;
  lastSaid = text;
  const p = document.createElement('p');
  p.textContent = text;
  announcer.append(p);
  while (announcer.children.length > 3) announcer.firstElementChild.remove();
}

function buzz(pattern) {
  if (!settings.vibration || typeof navigator.vibrate !== 'function') return;
  // Browsers refuse to vibrate before the first tap on the page
  if (navigator.userActivation && !navigator.userActivation.hasBeenActive) return;
  try { navigator.vibrate(pattern); } catch { /* not allowed */ }
}

const face = (card, mini = false) => cardSVG(card, { fourColor: settings.fourColor, mini });
const root = $('.table');
const view = new TableView(root, {
  face,
  announce: (t) => announce(t),
  sound: (name, opts) => sound(name, opts),
  nope: (card, text) => {
    sound('tick');
    if (session?.human) buzz(24);
    if (text) {
      view.note(text, card);
      const long = session?.state ? reasonLong(session.state, card, 0) : null;
      announce(long || text);
    }
  },
  tapCentre: () => showLastTrick(),
  shown: () => syncPause(),
});

let session = null; // the Session playing now (demo or your game)
let seated = false;
let listOk = false;
let errorText = '';
let demoOff = false;
let demoTimer = 0;
let hintBot = null;
let hintBotId = null;
let listOpen = false;

// ---- Bots and names ----

function botIndex(id) {
  return allBots().findIndex((b) => b.id === id);
}

function botInfo(id, name) {
  const b = botById(id);
  const n = keepTag(name || (b ? b.name : ''));
  return { id, name: n, mark: markOf(b), tint: tintOf(id, botIndex(id)) };
}

// The first two trained bots in the manifest, then the rule bots
function defaultLineup() {
  const bots = allBots();
  const trained = bots.filter((b) => b.kind !== 'rule').map((b) => b.id);
  const rules = bots.filter((b) => b.kind === 'rule').map((b) => b.id);
  return [...trained.slice(0, 2), ...rules].slice(0, 3);
}

// The rule bots, in the registry's order: they need no download
const ruleIds = () => allBots().filter((b) => b.kind === 'rule').map((b) => b.id);

// Replaces the seats that fail `keep` with rule bots that aren't at the table yet
function withRuleBots(lineup, keep) {
  const spare = ruleIds().filter((id) => !lineup.some((x, i) => x === id && keep(x, i)));
  return lineup.map((id, i) => (keep(id, i) ? id : spare.shift() || ruleIds()[0]));
}

// The lineup that can actually play: unknown bots, and trained bots that can't load, are
// replaced by rule bots
function playable(lineup) {
  return withRuleBots(lineup, (id) => !!botById(id) && !(isTrained(id) && loadState(id) === 'failed'));
}

// The demo seats only bots that are ready now, so it starts moving at once on any network:
// a trained bot still downloading sits out (a rule bot, under its own name, plays instead)
function demoLineup(lineup) {
  return withRuleBots(lineup, (id) => !isTrained(id) || loadState(id) === 'ready');
}

// Display names, each bracket kept on one line; a second copy of a bot is "Ensemble 2 (System B)".
// short: without the bracket ("Ensemble 2"), for the table and the game's messages
function dupNames(ids, short = false) {
  const seen = {};
  return ids.map((id) => {
    const [main, tag] = nameParts(botById(id)?.name || id);
    seen[main] = (seen[main] || 0) + 1;
    const name = seen[main] === 1 ? main : `${main} ${seen[main]}`;
    return short || !tag ? name : keepTag(`${name} ${tag}`);
  });
}

// The demo's bottom seat: a rule bot that isn't already at the table
function demoBottom(lineup) {
  const ids = ruleIds();
  return ids.find((id) => !lineup.includes(id)) || ids[0];
}

// The seat list: what the bot does, then (trained bots) how strong it is and its download
function botNote(b) {
  const text = b.description || (b.kind === 'rule' ? 'A rule bot.' : 'A trained neural network.');
  if (b.kind === 'rule') return { text, more: '' };
  const facts = [];
  const pts = b.stats?.vs_xinxin_greedy;
  if (Number.isFinite(pts)) facts.push(`${pts.toFixed(2)} points a hand against xinxin (xinxin\u00a0itself:\u00a0${XINXIN.toFixed(2)})`); // the reference figure wraps as one piece
  if (loadState(b.id) === 'failed') facts.push('couldn’t load');
  else if (loadState(b.id) !== 'ready') facts.push(`${megabytes(sizeOf(b.id))} download`);
  return { text, more: facts.join(' · ') };
}

// The bot that gives hints: the first trained bot with one network, else the first trained bot
function hintBotEntry() {
  const trained = allBots().filter((b) => b.kind !== 'rule');
  return trained.find((b) => b.kind === 'A') || trained[0] || null;
}

// ---- Loading the bots ----

function failureText(ids) {
  if (openedFromFile()) {
    return 'The trained bots can’t load when this page is opened as a file. Serve the website folder over http (for example <code>python3 -m http.server</code>). The rule bots work here.';
  }
  const names = ids.map((id) => botById(id)?.name || id);
  return `${esc(names.length ? names.join(' and ') : 'The trained bots')} couldn’t load. Check your connection; the rule bots still work.`;
}

const botRng = (seed, seat) => (seed === null || seed === undefined ? undefined : makeRng(`${seed}:bot:${seat}`));

// A function that makes one seat's bot when the game first needs it. A trained bot's weights
// download in the background (one more try if that fails); null if it can't load.
function makerFor(id, opts) {
  return async () => {
    if (isTrained(id) && !(await ensureBot(id)) && !(await ensureBot(id))) {
      errorText = failureText([id]);
      return null;
    }
    return makeBot(id, opts);
  };
}

// Seats whose trained bot is still downloading show a brass ring that fills around the avatar
let seatIds = [null, null, null, null];
let loadFrame = 0;
function drawLoading() {
  loadFrame = 0;
  seatIds.forEach((id, s) => {
    const busy = id && isTrained(id) && loadState(id) !== 'ready' && loadState(id) !== 'failed';
    view.setLoading(s, busy ? loadProgress(id) : null);
  });
}
onBotLoad((id, fraction, st) => {
  if (!loadFrame) loadFrame = requestAnimationFrame(drawLoading);
  // The seat list says "download" until a bot is ready
  if ((st === 'ready' || st === 'failed') && !seated && !listOpen) renderStart();
});

// ---- The start sheet ----

const startEl = $('.start');
const start = new StartSheet(startEl, {
  onDeal: () => dealMeIn(),
  onResume: () => resumeGame(),
  onPick: (seat, id) => {
    const seats = setup.seats.slice();
    seats[seat - 1] = id; // the same bot may sit in several seats
    setup.seats = seats;
    store.saveSetup(setup);
    preload(seats);
    renderStart();
    if (!seated) scheduleDemo(150);
  },
  onList: (on) => {
    listOpen = on;
    syncPause();
    if (!on) measureSheet();
  },
});

function renderStart() {
  const lineup = playable(setup.seats);
  const names = dupNames(lineup);
  start.render({
    seats: lineup.map((id, i) => botInfo(id, names[i])),
    bots: allBots().map((b) => ({ ...botInfo(b.id), note: botNote(b) })),
    saved: saved ? { hand: saved.handIndex + 1, points: saved.scores[0] } : null,
    error: errorText,
    fair: FAIR,
  });
  measureSheet();
}

// The table makes room for the sheet: under it on phones and desktops, beside it in landscape
function measureSheet() {
  if (seated) {
    view.setSheet(0, 0);
    return;
  }
  if (listOpen) return; // the demo waits under the list; the table keeps its place
  const land = window.innerHeight < 520 && window.innerWidth > window.innerHeight;
  const r = startEl.getBoundingClientRect();
  if (land) view.setSheet(0, Math.round(window.innerWidth - r.left));
  else view.setSheet(Math.round(window.innerHeight - r.top), 0);
}
new ResizeObserver(() => measureSheet()).observe(startEl);

function showStart(on) {
  startEl.classList.toggle('is-away', !on);
  startEl.inert = !on;
  root.classList.toggle('is-demo', on);
  setQuiet(on);
}

// ---- Sessions ----

function stopSession() {
  clearTimeout(demoTimer);
  if (session) session.stop();
  session = null;
  view.note(null);
  view.hintNote(null);
}

async function runSession(s) {
  let result;
  try {
    result = await s.run();
  } catch (e) {
    console.error(e);
    if (s === session) showError();
    return;
  }
  if (s !== session) return; // replaced by another session
  if (result === 'failed') {
    if (s.human) leaveSeat();
    else {
      renderStart();
      scheduleDemo(0);
    }
  } else if (result === 'restart') {
    startDemo();
  } else if (result === 'again') {
    startGame({ lineup: s.lineup, seed: urlSeed ?? randomSeed() });
  } else if (result === 'change') {
    leaveSeat();
  }
}

function scheduleDemo(ms) {
  clearTimeout(demoTimer);
  if (seated || demoOff) return;
  demoTimer = setTimeout(startDemo, ms);
}

// Four bots play while you choose: every hand face down, the trick face up. Only bots that
// are ready sit at the demo; once your opponents have downloaded, the next hand seats them.
function startDemo() {
  if (seated || demoOff) return;
  stopSession();
  const wanted = playable(setup.seats);
  const lineup = demoLineup(wanted);
  const bottom = demoBottom(lineup);
  const ids = [bottom, ...lineup];
  const names = dupNames(ids, true);
  seatIds = ids;
  view.setSeats(ids.map((id, i) => botInfo(id, names[i])), false);
  drawLoading();
  const seed = urlSeed !== null ? `${urlSeed}:demo` : randomSeed();
  const makers = ids.map((id, s) => makerFor(id, { greedy: true, rng: s ? botRng(urlSeed !== null ? seed : null, s) : undefined }));
  // After a hand: start afresh if a trained bot that sat out has downloaded since
  const restart = () => demoLineup(playable(setup.seats)).some((id, i) => isTrained(id) && id !== lineup[i]);
  session = new Session({ view, makers, names, lineup, target: 100, seed, human: false, settings, hooks: { sound, restart } });
  syncPause();
  runSession(session);
}

async function dealMeIn() {
  if (saved) {
    const v = await choose({
      title: 'Start a new game?',
      body: `Your saved game (hand ${saved.handIndex + 1}, ${plural(saved.scores[0], 'point')}) will be lost.`,
      buttons: [{ label: 'Keep it', value: 'no' }, { label: 'New game', value: 'yes', primary: true, focus: true }],
      dismiss: 'no',
    });
    if (v !== 'yes') return;
  }
  startGame({ lineup: playable(setup.seats), seed: urlSeed ?? randomSeed() });
}

function resumeGame() {
  if (!saved) return;
  startGame({ lineup: saved.lineup, seed: saved.seed, resume: saved });
}

// Seats you: stops the demo, deals (the bots load meanwhile) or resumes
function startGame({ lineup, seed, resume = null, seedBots = urlSeed !== null }) {
  stopSession();
  seated = true;
  store.markSeated(true);
  start.closeList(false);
  showStart(false);
  if (!resume) {
    store.clearGame();
    saved = null;
  }
  let match;
  try {
    match = resume ? restoreMatch(resume) : undefined;
  } catch (e) {
    console.warn('Could not resume the saved game:', e);
    store.clearGame();
    saved = null;
    resume = null;
    match = undefined;
  }
  const names = ['You', ...dupNames(lineup, true)];
  seatIds = [null, ...lineup];
  view.setSeats([null, ...lineup.map((id, i) => botInfo(id, names[i + 1]))], true);
  view.setSheet(0, 0);
  view.setTotals(resume ? resume.scores : [0, 0, 0, 0]);
  // The deal and your pass never wait for downloads; a bot is waited for only when it must act
  preload(lineup);
  drawLoading();
  const makers = [null, ...lineup.map((id, i) => makerFor(id, { greedy: true, rng: botRng(seedBots ? seed : null, i + 1) }))];
  saved = null;
  session = new Session({
    view, makers, memory: resume ? resume.memory : null, names, lineup, target: resume ? resume.target : 100, seed, human: true, settings, match,
    hooks: {
      waitBot: (seat, on) => view.waitFor(seat, on ? names[seat] : null),
      save: (snap) => store.saveGame(snap),
      sound,
      buzz,
      announce,
      record: (result) => {
        stats.hands += 1;
        stats.points += result.penalties[0];
        if (result.gameOver) {
          stats.games += 1;
          if (result.winners.includes(0)) stats.wins += 1;
          store.clearGame();
        }
        store.saveStats(stats);
      },
      scorepad: (info) => {
        const choice = openScorepad({ ...info, avatars: padAvatars() }, 'hand');
        const paper = topSheet()?.box;
        if (paper) view.moonCut(paper.offsetTop); // a moon fan the sheet would cut through goes away
        return choice;
      },
      turn: () => { if (settings.hints) showHint(); },
      turnEnd: () => hideHint(),
    },
  });
  if (resume) announce(`Resumed your game at hand ${resume.handIndex + 1}.`);
  syncPause();
  runSession(session);
}

function padAvatars() {
  return view.seats.map((info) => (info ? avatarHTML(info.mark, info.tint, 'is-s') : '<span class="avatar is-s is-you" aria-hidden="true"><b>Y</b></span>'));
}

// Back to the start sheet: the demo starts again
function leaveSeat() {
  stopSession();
  seated = false;
  store.markSeated(false);
  saved = store.loadGame();
  showStart(true);
  renderStart();
  scheduleDemo(0);
}

// "New game" and "Change opponents" during a game ask first
async function gameAction(action) {
  if (!session || !session.human) return;
  const s = session;
  const v = await choose({
    title: action === 'new' ? 'Start a new game?' : 'Change opponents?',
    body: 'This game will be lost.',
    buttons: [{ label: 'Keep playing', value: 'no' }, { label: action === 'new' ? 'New game' : 'Change opponents', value: 'yes', primary: true, focus: true }],
    dismiss: 'no',
  });
  if (v !== 'yes' || s !== session) return;
  store.clearGame();
  saved = null;
  if (action === 'new') startGame({ lineup: s.lineup, seed: urlSeed ?? randomSeed() });
  else {
    setup.seats = s.lineup.slice();
    store.saveSetup(setup);
    leaveSeat();
  }
}

function showError() {
  const dlg = openModal({
    kind: 'card', name: 'error', labelId: 'err-title',
    html: '<h2 class="card-title" id="err-title">Something went wrong</h2><p class="card-text">Reload the page to try again. Your game was saved after the last move.</p>' +
      '<div class="card-actions"><button type="button" class="btn-primary" data-autofocus data-reload>Reload</button></div>',
  });
  dlg.box.querySelector('[data-reload]').addEventListener('click', () => location.reload());
}

// ---- Hints ----

async function showHint(force = false) {
  const s = session;
  if (!s || !s.human || (s.waiting !== 'play' && s.waiting !== 'pass')) return;
  if (!settings.hints && !force) return;
  const entry = hintBotEntry();
  if (!entry) return;
  const ok = (await loadList()) && (await ensureBot(entry.id));
  if (!ok || s !== session || (s.waiting !== 'play' && s.waiting !== 'pass')) return;
  if (!hintBot || hintBotId !== entry.id) {
    hintBot = await makeBot(entry.id, { greedy: true });
    hintBotId = entry.id;
  }
  if (s !== session) return;
  const st = s.state;
  if (s.waiting === 'play') {
    const card = hintBot.pick(st);
    view.hand.setHint([card]);
    view.hintNote(`${entry.name} would play ${cardName(card)}`, card);
    announce(`${entry.name} would play the ${cardName(card)}.`);
  } else {
    const copy = st.clone();
    const picks = [];
    for (let i = 0; i < 3; i++) {
      const card = hintBot.pick(copy);
      picks.push(card);
      copy.apply(card);
    }
    view.hand.setHint(picks);
    const sorted = view.hand.cards.filter((c) => picks.includes(c));
    view.hintNote(`${entry.name} would pass ${sorted.map(cardName).join(' ')}`, sorted[1]);
    announce(`${entry.name} would pass ${sorted.map(cardName).join(', ')}.`);
  }
}

function hideHint() {
  view.hand.clearHint();
  view.hintNote(null);
}

// ---- Menu, last trick, score sheet ----

// A tap on the middle of the table shows the last finished trick, at any time
function showLastTrick() {
  const s = session;
  if (!s || !s.human || !s.state) return false;
  return view.showLast(s.state.lastCompletedTrick());
}

function menuLastTrick() {
  const s = session;
  if (!s || !s.human || !s.state) return;
  view.showLast(s.state.lastCompletedTrick());
}

function showScores() {
  const s = session;
  if (!s || !s.human) return;
  const m = s.match;
  openScorepad({
    title: 'Score sheet',
    history: m.history.map((h) => h.penalties),
    totals: m.scores.slice(),
    names: s.names.slice(),
    avatars: padAvatars(),
    target: m.target,
  }, 'view');
}

function showMenu(viewName) {
  const st = session?.state;
  openMenu({
    view: viewName,
    seated: !!(session && session.human),
    hasLast: !!(st && st.numTricksDone > 0),
    settings,
    vibrates: typeof navigator.vibrate === 'function',
    record: stats.hands ? stats : null,
    onAction: (a) => {
      if (a === 'new' || a === 'change') gameAction(a);
      else if (a === 'last') setTimeout(menuLastTrick, 240);
      else if (a === 'scores') setTimeout(showScores, 60);
    },
    onSetting: (key, value) => {
      settings[key] = value;
      store.saveSettings(settings);
      if (key === 'fourColor') view.redrawFaces();
      if (key === 'speed') setMotion(motionFor());
      if (key === 'hints') {
        if (value) showHint();
        else hideHint();
      }
    },
  });
}

$('#menu-btn').addEventListener('click', () => showMenu());

const muteBtn = $('#sound-btn');
function drawMute() {
  muteBtn.innerHTML = isMuted() ? ICONS.muted : ICONS.sound;
  muteBtn.setAttribute('aria-pressed', String(isMuted()));
}
muteBtn.addEventListener('click', () => {
  setMuted(!isMuted());
  drawMute();
});
drawMute();

// ---- Keys: arrows reach your hand, H shows a hint, L the last trick ----

document.addEventListener('keydown', (e) => {
  if (sheetOpen() || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target.closest && e.target.closest('.start, input, textarea, select')) return;
  const k = e.key.toLowerCase();
  const inHand = e.target.closest && e.target.closest('.hand');
  if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight') && !inHand && session?.human && session.waiting && session.waiting !== 'dialog') {
    e.preventDefault();
    view.hand.focus();
  } else if (k === 'h' && session?.human) {
    e.preventDefault();
    showHint(true);
  } else if (k === 'l' && session?.human) {
    e.preventDefault();
    menuLastTrick();
  }
});

// A tap during the deal puts every card in place at once
root.addEventListener('pointerdown', (e) => {
  if (view.dealing && !e.target.closest('button, a')) view.skipDeal();
}, true);

// ---- Pausing and layout ----

function syncPause() {
  const pause = document.hidden || sheetOpen() || listOpen || !!view.lastShown;
  if (session) session.pause(pause);
}
onSheetsChange(() => syncPause());
document.addEventListener('visibilitychange', () => {
  pauseFlights(document.hidden);
  syncPause();
});

let frame = 0;
window.addEventListener('resize', () => {
  cancelAnimationFrame(frame);
  frame = requestAnimationFrame(() => {
    measureSheet();
    view.relayout();
  });
});

// ---- Start ----

setup.seats = setup.seats || ['', '', ''];
showStart(true);
renderStart();

// The demo starts at once with bots that need no download; the trained bots' weights load
// in the background, your chosen opponents first
const resuming = !!(saved && store.wasSeated() && !hasUrlLineup && !debug);
if (!resuming) scheduleDemo(0);

(async () => {
  listOk = await loadList();
  if (!listOk) errorText = failureText([]);
  // An empty or unknown seat gets the default lineup's bot
  const defaults = defaultLineup();
  setup.seats = setup.seats.map((id, i) => (botById(id) ? id : defaults[i]));
  urlLineup.forEach((id, i) => {
    if (id && botById(id)) setup.seats[i] = id;
  });
  store.saveSetup(setup);
  preload(resuming ? saved.lineup : setup.seats);
  renderStart();
  if (resuming) resumeGame();
})();

// ---- Test hooks: ?debug=1 ----

if (debug) {
  const ids = (cards) => cards.map((c) => (typeof c === 'string' ? parseCard(c) : c));
  window.BH = {
    state() {
      const s = session;
      const st = s?.state || null;
      const d = topSheet();
      return {
        mode: s ? (s.human ? 'game' : 'demo') : seated ? 'loading' : 'idle',
        waiting: s ? s.waiting : null,
        dialog: d ? d.name : null,
        phase: st ? st.phase : null,
        currentPlayer: st ? st.currentPlayer : -1,
        handIndex: s ? s.match.handIndex : 0,
        tricksDone: st ? st.numTricksDone : 0,
        numCardsPlayed: st ? st.numCardsPlayed : 0,
        hand: st ? st.hand(0) : [],
        legal: s && s.human && s.waiting === 'play' ? st.legalActions() : [],
        passDir: st ? st.passDir : null,
        scores: s ? s.match.scores.slice() : null,
        pointsTaken: st ? st.pointsTaken() : null,
        target: s ? s.match.target : null,
        lineup: s ? s.lineup.slice() : playable(setup.seats),
        names: s ? s.names.slice() : null,
        gameOver: s ? s.match.isOver() : false,
        layout: view.L ? view.L.mode : null,
      };
    },
    legal() {
      const s = session;
      if (!s || !s.human) return [];
      if (s.waiting === 'play') return s.state.legalActions();
      if (s.waiting === 'pass') return s.state.hand(0);
      return [];
    },
    play(card) {
      const s = session;
      const c = ids([card])[0];
      if (!s || s.waiting !== 'play' || !s.state.isLegal(c)) return false;
      view.hand.finish(c);
      return true;
    },
    pass(cards) {
      const s = session;
      if (!s || s.waiting !== 'pass') return false;
      if (!view.hand.setPicks(ids(cards)) || view.hand.picked.length !== 3) return false;
      return view.hand.confirmPass();
    },
    // Starts a game at once (no confirmation). lineup: [left, across, right]
    async startGame({ lineup = setup.seats, seed } = {}) {
      demoOff = true;
      startGame({ lineup: lineup.slice(), seed: seed ?? urlSeed ?? randomSeed(), seedBots: seed !== undefined || urlSeed !== null });
      return !!session;
    },
    setSpeed(speed) {
      if (!['instant', 'fast', 'normal', 'relaxed'].includes(speed)) return false;
      settings.speed = speed;
      setMotion(motionFor());
      return true;
    },
    skipDemo() {
      demoOff = true;
      if (session && !session.human) stopSession();
    },
    // Presses the main button of the open sheet (Next hand, Play again)
    next() {
      const d = topSheet();
      const b = d && (d.box.querySelector('[data-autofocus]') || d.box.querySelector('.btn-primary'));
      if (!b) return false;
      b.click();
      return true;
    },
    // Presses a sheet button by its value ('next', 'change', 'again', 'yes', 'no', 'close')
    choose(value) {
      const d = topSheet();
      const b = d && d.box.querySelector(`[data-value="${value}"]`);
      if (!b) return false;
      b.click();
      return true;
    },
    menu: (v) => showMenu(v),
    lastTrick: () => menuLastTrick(),
    hint: () => showHint(true),
    raw: () => session?.state || null,
    session: () => session,
    view: () => view,
  };
}
