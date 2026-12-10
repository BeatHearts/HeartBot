// What the content pages say about the trained bots comes from bots/manifest.json, read at load
// time, so the team can swap bots without editing any HTML. FALLBACK is only used when the
// manifest can't be read (for example when a page is opened straight from the disk).

import { loadManifest } from '../bots/registry.js';
import { keepTag } from '../ui/art.js';

// xinxin's own points per hand in the seat our bots are measured in (3 copies of xinxin around it)
export const XINXIN = 8.58;

// A copy of the manifest's entries as they were when these pages were written
const FALLBACK = [
  {
    id: 'system-a', name: 'Soloist (System A)', kind: 'A', input: 1040, dtype: 'float16',
    description: 'One neural network that passes and plays every card.',
    nets: { policy: { layers: [1040, 256, 256, 52] } },
    stats: { hands_trained: 3000000, vs_xinxin_greedy: 7.205, vs_xinxin_sampled: 7.557 },
  },
  {
    id: 'system-b', name: 'Ensemble (System B)', kind: 'B', input: 1040, dtype: 'float16',
    description: 'Five specialist networks, and a sixth that picks which one makes each move.',
    nets: Object.fromEntries([['selector', [1045, 256, 256, 5]],
      ...['normal_passer', 'moon_passer', 'normal_player', 'shooter', 'blocker'].map((name) => [name, [1040, 256, 256, 52]])]
      .map(([name, layers]) => [name, { layers }])),
    stats: { hands_trained: 3000000, vs_xinxin_greedy: 7.907, vs_xinxin_sampled: 8.329 },
  },
];

let loading = null;

// The trained bots, in manifest order
export function trainedBots() {
  if (!loading) {
    loading = loadManifest('bots/')
      .then((manifest) => manifest.bots)
      .catch((err) => {
        console.warn('Could not read bots/manifest.json, so the pages show the numbers saved with them.', err);
        return FALLBACK;
      })
      .then((bots) => bots.map((bot) => ({ ...bot, name: keepTag(bot.name) }))); // "(System A)" never splits
  }
  return loading;
}

// ---- Text helpers ----

const ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
export function esc(text) {
  return String(text ?? '').replace(/[&<>"']/g, (ch) => ESCAPES[ch]);
}

const isNumber = (x) => typeof x === 'number' && Number.isFinite(x);

// 7.205 -> "7.21"; "–" when the number is missing
export function points(x) {
  return isNumber(x) ? (Math.round(x * 100 + 1e-9) / 100).toFixed(2) : '–';
}

// 1040 -> "1,040"
export function count(n) {
  return isNumber(n) ? n.toLocaleString('en-US') : '';
}

// 3000000 -> "3 million", 1500000 -> "1.5 million", 800000 -> "800,000"
export function hands(n) {
  if (!isNumber(n)) return '–';
  if (n >= 1e6) return `${Number((n / 1e6).toFixed(2))} million`;
  return count(n);
}

const WORDS = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve'];

// 7 -> "seven" (numbers past the word list stay digits)
export function words(n) {
  return Number.isInteger(n) && n >= 0 && n < WORDS.length ? WORDS[n] : String(n);
}

// [1040, 256, 256, 52] -> "two hidden layers of 256 units"
export function hiddenLayers(layers) {
  const hidden = Array.isArray(layers) ? layers.slice(1, -1) : [];
  if (!hidden.length) return '';
  const n = hidden.length >= WORDS.length ? String(hidden.length) : WORDS[hidden.length];
  const noun = hidden.length === 1 ? 'hidden layer' : 'hidden layers';
  const sizes = hidden.every((size) => size === hidden[0]) ? count(hidden[0]) : list(hidden.map(count));
  return `${n} ${noun} of ${sizes} units`;
}

// ["a", "b", "c"] -> "a, b and c"
export function list(items) {
  if (items.length < 2) return items.join('');
  return `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`;
}

// 691304 -> "0.7 MB", 4126226 -> "4.1 MB"
export function megabytes(bytes) {
  return `${(bytes / 1e6).toFixed(1)}\u00A0MB`; // no line break inside "4.1 MB"
}
