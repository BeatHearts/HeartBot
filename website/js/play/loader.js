// Loads the bots for the table: the list of trained bots, then their weights, with download
// progress for the seats. It uses the registry as it is, passing it a fetch that counts bytes.
// Nothing on the table waits for a download unless a bot has to act: rule bots need none.

import { loadManifest, listBots, createBot } from '../bots/registry.js';
import { weightBytes } from '../bots/net.js';

const BASE = 'bots/';

let manifest = null;
let manifestLoad = null;
const urlToBot = new Map(); // 'bots/system-b/selector.bin' -> 'system-b'
const received = new Map(); // url -> bytes received so far
const weights = new Map(); // bot id -> promise that resolves once its weights are decoded
const state = new Map(); // bot id -> 'loading' | 'ready' | 'failed'
const listeners = new Set();

function emit(id) {
  for (const fn of listeners) fn(id, progressOf(id), state.get(id));
}

// fn(id, fraction 0..1, 'loading' | 'ready' | 'failed'); returns a function that stops listening
export function onBotLoad(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

// The registry's fetch, plus a byte count for the weight files
async function countingFetch(url) {
  const response = await fetch(url, { cache: 'no-cache' });
  if (!response.ok) throw new Error(`could not load ${url}: ${response.status} ${response.statusText}`);
  const id = urlToBot.get(url);
  if (!id || !response.body) return response.arrayBuffer();
  const reader = response.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.byteLength;
    received.set(url, got);
    emit(id);
  }
  const bytes = new Uint8Array(got);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes.buffer;
}

// Loads bots/manifest.json once. Resolves to true, or false if it could not be loaded.
export function loadList() {
  if (!manifestLoad) {
    manifestLoad = loadManifest(BASE, countingFetch).then((data) => {
      manifest = data;
      urlToBot.clear();
      for (const entry of data.bots) {
        for (const net of Object.values(entry.nets)) urlToBot.set(BASE + net.file, entry.id);
      }
      return true;
    }, () => {
      manifestLoad = null; // the next call tries again
      return false;
    });
  }
  return manifestLoad;
}

export const openedFromFile = () => globalThis.location?.protocol === 'file:';

// Every bot the pickers offer: the trained ones (once the list is loaded), then the rule bots
export function allBots() {
  return listBots();
}

export function botById(id) {
  return listBots().find((bot) => bot.id === id) || null;
}

export function isTrained(id) {
  const bot = botById(id);
  return !!bot && bot.kind !== 'rule';
}

// Download size of a trained bot's weights, from its layer sizes
export function sizeOf(id) {
  const entry = manifest && manifest.bots.find((bot) => bot.id === id);
  return entry ? weightBytes(entry) : 0;
}

function progressOf(id) {
  if (state.get(id) === 'ready') return 1;
  const total = sizeOf(id);
  if (!total) return 0;
  let got = 0;
  for (const [url, bytes] of received) if (urlToBot.get(url) === id) got += bytes;
  return Math.min(1, got / total);
}

export const loadState = (id) => (isTrained(id) ? state.get(id) || 'idle' : 'ready');
export const loadProgress = (id) => (isTrained(id) ? progressOf(id) : 1);

// Downloads these trained bots in the background, one at a time and smallest first, so the
// first one is ready as soon as possible. Nothing waits for this.
const queue = [];
let pumping = false;
export function preload(ids) {
  const wanted = [...new Set(ids)].filter((id) => isTrained(id) && !weights.has(id) && !queue.includes(id));
  queue.push(...wanted);
  queue.sort((a, b) => sizeOf(a) - sizeOf(b));
  pump();
}

async function pump() {
  if (pumping) return;
  pumping = true;
  while (queue.length) {
    const id = queue.shift();
    if (!weights.has(id)) await ensureBot(id);
  }
  pumping = false;
}

// Makes sure a bot's weights are downloaded and decoded. Rule bots are ready at once.
// Resolves to true, or false if the download failed (the next call tries again).
export function ensureBot(id) {
  if (!isTrained(id)) return Promise.resolve(true);
  let loading = weights.get(id);
  if (!loading) {
    const i = queue.indexOf(id);
    if (i >= 0) queue.splice(i, 1);
    state.set(id, 'loading');
    for (const url of received.keys()) if (urlToBot.get(url) === id) received.delete(url);
    emit(id);
    loading = createBot(id).then(() => {
      state.set(id, 'ready');
      emit(id);
      return true;
    }, () => {
      state.set(id, 'failed');
      weights.delete(id);
      emit(id);
      return false;
    });
    weights.set(id, loading);
  }
  return loading;
}

// A new bot for one seat (its weights must be loaded, or it waits for them)
export function makeBot(id, options) {
  return createBot(id, options);
}
