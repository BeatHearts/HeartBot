// Small pieces of art shared by the table and the pages: bot avatars, the brand mark and icons.
//
// An avatar is the bot's emblem, drawn from card pips, on a tinted disc (a bot without one gets
// its monogram); even the lighter tint gives the cream mark 4.5:1. The tint follows the bot's
// place in the registry's list (js/bots/registry.js listBots), so every bot keeps its own colour
// and no bot name is written here.

import { SUIT_SHAPES } from './card-art.js';

const TINTS = [
  ['#357269', '#1b4640'], // teal
  ['#5163a6', '#232d5c'], // indigo
  ['#656e38', '#414a1f'], // olive
  ['#985839', '#552d19'], // rust
  ['#616a76', '#343b45'], // slate
  ['#7b5c97', '#3c2757'], // plum
  ['#7e662e', '#544017'], // ochre
  ['#48734d', '#244229'], // moss
];

// "Soloist (System A)" -> ['Soloist', '(System A)']; a name without a bracket -> [name, '']
export function nameParts(name) {
  const text = String(name ?? '').trim();
  const m = /^(.*?)\s+(\([^()]*\))$/.exec(text);
  return m ? [m[1], m[2]] : [text, ''];
}

// Keeps a name's bracket on one line: "Soloist (System A)" -> "Soloist (System\u00a0A)"
export const keepTag = (name) => String(name ?? '').replace(/\([^()]*\)/g, (tag) => tag.replace(/ /g, '\u00a0'));

// "Soloist (System A)" -> "S", "Opportunist" -> "O", "Cautious" -> "C"
function monogram(name) {
  return (nameParts(name)[0] || '?').charAt(0).toUpperCase();
}

function hash(text) {
  let h = 0;
  for (let i = 0; i < text.length; i++) h = (h * 31 + text.charCodeAt(i)) >>> 0;
  return h;
}

// index: the bot's place in listBots(), or -1 when unknown (then the id picks a tint)
export function tintOf(id, index = -1) {
  const i = index >= 0 ? index : hash(String(id));
  return TINTS[i % TINTS.length];
}

// One pip (0 clubs, 1 diamonds, 2 hearts, 3 spades) placed on an emblem's 100 x 100 grid
const pip = (s, x, y, size, fill = '') =>
  `<g transform="translate(${x} ${y}) scale(${size / 100})"${fill ? ` fill="${fill}"` : ''}>${SUIT_SHAPES[s]}</g>`;

// Emblems that say how a bot plays, drawn in the disc's cream (currentColor)
const EMBLEMS = {
  spade: pip(3, 19, 17, 62), // one network: one big spade
  ring: [[39, 15], [62.8, 32.3], [53.7, 60.2], [24.3, 60.2], [15.2, 32.3]].map(([x, y]) => pip(3, x, y, 22)).join('') +
    '<circle cx="50" cy="51" r="5"/>', // a team: five specialists around their selector
  shield: '<path d="M50 10L80 21V45C80 66 67 80 50 89 33 80 20 66 20 45V21Z" fill="none" stroke="currentColor" stroke-width="6.5" stroke-linejoin="round"/>' +
    pip(2, 34, 33, 32), // keeps its hearts safe
  arrow: pip(2, 24, 25, 52) + '<path d="M92 8L88.5 24.5 75.5 11.5Z"/>' +
    '<path d="M11 89L30 70M70 30L81 19" fill="none" stroke="currentColor" stroke-width="6" stroke-linecap="round"/>' +
    '<path d="M15 85H6M15 85V94M22 78H13M22 78V87" fill="none" stroke="currentColor" stroke-width="4.5" stroke-linecap="round"/>', // goes for every heart
  crescent: '<path d="M44.98 20.01A34 34 0 1 0 77.82 57.54A25 25 0 1 1 44.98 20.01Z"/>' + pip(2, 52, 30, 24), // the moon, with a heart
  chevron: pip(0, 30, 8, 40) + '<path d="M27 60L50 82 73 60" fill="none" stroke="currentColor" stroke-width="9" stroke-linecap="round" stroke-linejoin="round"/>', // plays low
  die: '<g transform="rotate(-12 50 50)"><rect x="18" y="18" width="64" height="64" rx="12"/>' +
    pip(3, 26, 26, 19, '#1d1f24') + pip(2, 55, 26, 19, '#b3122b') + pip(1, 26, 55, 19, '#b3122b') + pip(0, 55, 55, 19, '#1d1f24') + '</g>',
};

// What a bot's avatar shows: the emblem a rule bot names in js/bots/registry.js, or for a trained
// bot the one its design gets (kind A, one network: a spade; kind B, a team: a ring of five), else its monogram
export function markOf(bot) {
  if (!bot) return '?';
  return bot.emblem || (bot.kind === 'A' ? 'spade' : bot.kind === 'B' ? 'ring' : '') || monogram(bot.name);
}

// The avatar disc. mark: an emblem's name (see EMBLEMS) or a letter; tint: [light, dark]
export function avatarHTML(mark, tint, extra = '') {
  const inner = EMBLEMS[mark]
    ? `<svg class="emblem" viewBox="0 0 100 100" fill="currentColor" aria-hidden="true" focusable="false">${EMBLEMS[mark]}</svg>`
    : `<b>${mark}</b>`;
  return `<span class="avatar${extra ? ` ${extra}` : ''}" style="--a1:${tint[0]};--a2:${tint[1]}" aria-hidden="true">${inner}</span>`;
}

// Brand mark: a small cream card with a red heart, tilted as if just put down
export const BRAND_MARK = '<svg class="mark" viewBox="0 0 22 24" aria-hidden="true" focusable="false">' +
  '<g transform="rotate(-8 11 12)"><rect x="3.5" y="2.5" width="15" height="19.5" rx="2.2" fill="#f7f1e3" stroke="#c9bda5" stroke-width=".8"/>' +
  '<path d="M11 17.2c-.5-.5-4.6-3.1-4.7-5.9-.1-1.7 1.1-2.8 2.4-2.8.98 0 1.78.56 2.3 1.5.52-.94 1.32-1.5 2.3-1.5 1.3 0 2.5 1.1 2.4 2.8-.1 2.8-4.2 5.4-4.7 5.9Z" fill="#b3122b"/></g></svg>';

const ic = (body, extra = '') =>
  `<svg class="ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"${extra}>${body}</svg>`;

export const ICONS = {
  menu: ic('<path d="M4.5 7h15M4.5 12h15M4.5 17h15"/>'),
  close: ic('<path d="M6.5 6.5l11 11M17.5 6.5l-11 11"/>'),
  back: ic('<path d="M14.5 5.5L8 12l6.5 6.5"/>'),
  next: ic('<path d="M9.5 5.5L16 12l-6.5 6.5"/>'),
  sound: ic('<path d="M4 9.5h3.2L12 5.6v12.8l-4.8-3.9H4z"/><path d="M15.6 9.2a4 4 0 0 1 0 5.6M18.2 6.6a7.6 7.6 0 0 1 0 10.8"/>'),
  muted: ic('<path d="M4 9.5h3.2L12 5.6v12.8l-4.8-3.9H4z"/><path d="M16 9.5l5 5M21 9.5l-5 5"/>'),
  check: ic('<path d="M5.5 12.5l4 4 9-9"/>', ' stroke-width="2.2"'),
  left: ic('<path d="M19 12H5.5M11 6.5L5.5 12l5.5 5.5"/>'),
  right: ic('<path d="M5 12h13.5M13 6.5l5.5 5.5-5.5 5.5"/>'),
  up: ic('<path d="M12 19V5.5M6.5 11L12 5.5l5.5 5.5"/>'),
};
