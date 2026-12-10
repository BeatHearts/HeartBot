// Every bot the site can seat: the trained bots listed in bots/manifest.json (written by
// scripts/export_web.py), then the built-in rule bots.
//
//   await loadManifest();       // browser: fetches bots/manifest.json, relative to the page
//   listBots();                 // [{id, name, kind: 'A' | 'B' | 'rule', description, stats}], rule bots with an emblem
//   const bot = await createBot('system-b', { greedy: true }); // a NEW bot: make one per seat
//   const card = bot.pick(state); // afterwards bot.thought says what it thought
//
// In node, pass a base path or URL and a loader that reads files, for example:
//   await loadManifest(new URL('../website/bots/', import.meta.url).href, (url) => readFile(new URL(url)));
// Weights are downloaded once per bot id; every seat with that bot shares them.

import { decodeNet, fetchBytes } from './net.js';
import { SystemABot, SystemBBot, SPECIALISTS } from './neural.js';
import { RandomBot, LowBot, CautiousBot, ShooterBot, OpportunistBot } from './rules.js';

const RULE_BOTS = [
  {
    id: 'cautious',
    name: 'Cautious',
    emblem: 'shield', // its avatar (js/ui/art.js)
    description: "Ducks under the winning card when it can, and dumps the queen of spades, high spades and hearts when it can’t follow suit.",
    make: () => new CautiousBot(),
  },
  {
    id: 'shooter',
    name: 'Shooter',
    emblem: 'arrow',
    description: 'Tries to shoot the moon every hand. It passes its low cards, keeps the high ones and wins every trick it can.',
    make: () => new ShooterBot(),
  },
  {
    id: 'low',
    name: 'Low',
    emblem: 'chevron',
    description: 'Plays its lowest legal card and passes its three highest.',
    make: () => new LowBot(),
  },
  {
    id: 'opportunist',
    name: 'Opportunist',
    emblem: 'crescent',
    description: 'Plays like Shooter when it holds five or more queens, kings and aces, otherwise like Cautious. It switches to Cautious once someone else takes a point.',
    make: () => new OpportunistBot(),
  },
  {
    id: 'random',
    name: 'Random',
    emblem: 'die',
    description: 'Plays a random legal card.',
    make: (rng) => new RandomBot(rng),
  },
];

let manifest = null; // the loaded bots/manifest.json
let baseUrl = 'bots/'; // where it was loaded from; net files are relative to it
let loadBytes = fetchBytes;
const netCache = new Map(); // bot id -> promise of {netName: Net}

function joinUrl(base, file) {
  if (!base) return file; // no base: relative to the page (or the current folder)
  return base.endsWith('/') ? base + file : `${base}/${file}`;
}

// The loader may give an ArrayBuffer, a view of one (such as a node Buffer) or a string
function asText(data) {
  return typeof data === 'string' ? data : new TextDecoder().decode(data);
}

function checkManifest(data) {
  if (!data || data.version !== 1 || !Array.isArray(data.bots)) throw new Error('bots/manifest.json: expected {"version": 1, "bots": [...]}');
  const ids = new Set(RULE_BOTS.map((bot) => bot.id));
  for (const entry of data.bots) {
    const where = `bots/manifest.json, bot ${JSON.stringify(entry.id)}`;
    if (typeof entry.id !== 'string' || ids.has(entry.id)) throw new Error(`${where}: missing or repeated id`);
    ids.add(entry.id);
    if (entry.kind !== 'A' && entry.kind !== 'B') throw new Error(`${where}: kind must be "A" or "B"`);
    if (entry.dtype !== undefined && entry.dtype !== 'float16' && entry.dtype !== 'float32') {
      throw new Error(`${where}: dtype must be "float16" or "float32"`);
    }
    if (!entry.nets || typeof entry.nets !== 'object') throw new Error(`${where}: no nets`);
    const wanted = entry.kind === 'A' ? ['policy'] : ['selector', ...SPECIALISTS];
    for (const name of wanted) if (!entry.nets[name]) throw new Error(`${where}: no ${name} network`);
  }
}

// Loads the list of trained bots. base: the folder of manifest.json ('bots/' is next to the page).
// loader(url): (a promise of) the file's bytes; the default uses fetch. Returns the manifest.
export async function loadManifest(base = 'bots/', loader = fetchBytes) {
  const data = JSON.parse(asText(await loader(joinUrl(base, 'manifest.json'))));
  checkManifest(data);
  manifest = data;
  baseUrl = base;
  loadBytes = loader;
  netCache.clear();
  return data;
}

// Every bot: the trained ones from the manifest first (none before loadManifest), then the rule bots.
// stats (trained bots only, each may be missing): hands_trained, vs_xinxin_greedy, vs_xinxin_sampled
// (points per hand against 3 xinxin bots; lower is better).
export function listBots() {
  const neural = (manifest ? manifest.bots : []).map((entry) => ({
    id: entry.id,
    name: entry.name,
    kind: entry.kind,
    description: entry.description || '',
    stats: { ...(entry.stats || {}) },
  }));
  const rules = RULE_BOTS.map(({ id, name, description, emblem }) => ({ id, name, kind: 'rule', description, emblem, stats: {} }));
  return [...neural, ...rules];
}

// The networks of one trained bot, downloaded and decoded once per id
function netsFor(entry) {
  let loading = netCache.get(entry.id);
  if (!loading) {
    loading = Promise.all(Object.entries(entry.nets).map(async ([name, info]) => {
      const bytes = await loadBytes(joinUrl(baseUrl, info.file));
      return [name, decodeNet(bytes, info.layers, entry.dtype || 'float16')];
    })).then(Object.fromEntries);
    netCache.set(entry.id, loading);
    // A failed download can be tried again by the next createBot
    loading.catch(() => {
      if (netCache.get(entry.id) === loading) netCache.delete(entry.id);
    });
  }
  return loading;
}

// A new bot. greedy (trained bots): always the most likely card; false samples like in training.
// rng: () => float in [0, 1), for sampling (and the Random bot); each bot makes its own if left out.
export async function createBot(id, { greedy = true, rng } = {}) {
  const rule = RULE_BOTS.find((bot) => bot.id === id);
  if (rule) return rule.make(rng);
  const entry = manifest && manifest.bots.find((bot) => bot.id === id);
  if (!entry) throw new Error(`unknown bot ${JSON.stringify(id)}${manifest ? '' : ' (call loadManifest first)'}`);
  const nets = await netsFor(entry);
  if (entry.kind === 'A') return new SystemABot({ net: nets.policy, greedy, rng });
  return new SystemBBot({ selector: nets.selector, specialists: nets, greedy, rng });
}
