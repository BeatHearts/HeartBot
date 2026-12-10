// What the site remembers in localStorage: settings, the last lineup, the game in progress and
// your record. Every read is checked, and a broken value is dropped quietly.

const KEYS = {
  settings: 'beathearts:settings',
  setup: 'beathearts:setup',
  game: 'beathearts:game',
  stats: 'beathearts:stats',
};
// Set while you sit at the table in this tab, so coming back from another page resumes at once
const SEATED = 'beathearts:seated';

export const DEFAULT_SETTINGS = { speed: 'normal', fourColor: false, hints: false, vibration: true };

// Bot pacing. think: how long a bot holds its card before playing it; fly: the card's flight;
// trick: how long a finished trick stays before it is swept. About 900, 550 and 220ms a card.
export const SPEEDS = {
  relaxed: { think: 600, fly: 300, trick: 700 },
  normal: { think: 270, fly: 280, trick: 500 },
  fast: { think: 40, fly: 180, trick: 250 },
  instant: { think: 0, fly: 0, trick: 0 },
};

function read(key, store = globalThis.localStorage) {
  try {
    const text = store && store.getItem(key);
    return text ? JSON.parse(text) : null;
  } catch {
    return null;
  }
}

function write(key, value, store = globalThis.localStorage) {
  try {
    if (value === null) store.removeItem(key);
    else store.setItem(key, JSON.stringify(value));
  } catch {
    // storage full or switched off: the game still works, it just won't be remembered
  }
}

export function loadSettings() {
  const saved = read(KEYS.settings) || {};
  const out = { ...DEFAULT_SETTINGS };
  if (['relaxed', 'normal', 'fast'].includes(saved.speed)) out.speed = saved.speed;
  for (const key of ['fourColor', 'hints', 'vibration']) if (typeof saved[key] === 'boolean') out[key] = saved[key];
  return out;
}

export function saveSettings(settings) {
  const { speed, fourColor, hints, vibration } = settings;
  write(KEYS.settings, { speed: speed === 'instant' ? 'normal' : speed, fourColor, hints, vibration });
}

// {seats: [left, across, right] or null (nothing saved yet), target: 100}
export function loadSetup() {
  const saved = read(KEYS.setup) || {};
  const seats = Array.isArray(saved.seats) && saved.seats.length === 3 && saved.seats.every((s) => typeof s === 'string')
    ? saved.seats.slice() : null;
  return { seats, target: 100 };
}

export function saveSetup(setup) {
  if (setup.seats) write(KEYS.setup, { seats: setup.seats.slice(), target: 100 });
}

// The game in progress (see Session.snapshot in game.js), or null
export function loadGame() {
  const g = read(KEYS.game);
  const ok = g && g.v === 1 && Array.isArray(g.lineup) && g.lineup.length === 3
    && Array.isArray(g.scores) && g.scores.length === 4 && Number.isInteger(g.handIndex)
    && (g.target === 50 || g.target === 100) && (Number.isFinite(g.seed) || typeof g.seed === 'string');
  if (!ok) {
    if (g) write(KEYS.game, null);
    return null;
  }
  return g;
}

export function saveGame(snapshot) { write(KEYS.game, snapshot); }
export function clearGame() { write(KEYS.game, null); }

export function loadStats() {
  const s = read(KEYS.stats) || {};
  const num = (x) => (Number.isFinite(x) && x >= 0 ? x : 0);
  return { games: num(s.games), wins: num(s.wins), hands: num(s.hands), points: num(s.points) };
}

export function saveStats(stats) { write(KEYS.stats, stats); }

export function markSeated(on) {
  try {
    if (on) sessionStorage.setItem(SEATED, '1');
    else sessionStorage.removeItem(SEATED);
  } catch { /* ignore */ }
}

export function wasSeated() {
  try { return sessionStorage.getItem(SEATED) === '1'; } catch { return false; }
}
