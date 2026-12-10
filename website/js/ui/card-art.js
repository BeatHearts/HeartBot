// Card faces as SVG strings. The card stock itself (cream, grain, edge, corner radius, shadow)
// and the card back are CSS (css/base.css: .card and .card.back), so a face only draws ink.
//
// Card ids are the engine's (js/game/cards.js): id = rank * 4 + suit, suits 0 clubs,
// 1 diamonds, 2 hearts, 3 spades; ranks 0 = two ... 12 = ace. Q♠ = 43.
//
//   document.body.insertAdjacentHTML('afterbegin', SPRITE); // once per page
//   el.innerHTML = cardSVG(43);                               // the face of the Q♠
//   el.innerHTML = cardSVG(43, { mini: true });               // big index only, for tiny cards
//
// Every face is drawn on a 250 x 350 grid and scales to any size.

import { RANK_LABELS, QUEEN_SPADES, suit as suitOf, rank as rankOf, cardLongName, compareForDisplay } from '../game/cards.js';

export const INK = '#16181d';
export const RED = '#b3122b';
export const BLUE = '#1f5fbf';
export const GREEN = '#1d7a3e';
const GILT = '#b08a4a'; // the fine line inside a court panel
const SERIF = "'Iowan Old Style','Palatino Linotype',Palatino,'Book Antiqua',Georgia,serif";

// "Queen of spades": for aria-label
export function cardLabel(card) {
  const name = cardLongName(card);
  return name[0].toUpperCase() + name.slice(1);
}

// Hand order: clubs, diamonds, spades, hearts (the colours alternate), low to high
export function sortHand(cards) {
  return cards.slice().sort(compareForDisplay);
}

// Ink colour of a suit. fourColor: diamonds blue, clubs green.
export function suitColor(suit, fourColor = false) {
  if (suit === 2) return RED;
  if (suit === 1) return fourColor ? BLUE : RED;
  if (suit === 0) return fourColor ? GREEN : INK;
  return INK;
}

// The four suit shapes on a 100 x 100 grid: clubs, diamonds, hearts, spades (SVG markup)
export const SUIT_SHAPES = [
  '<circle cx="50" cy="28.5" r="19"/><circle cx="27" cy="57.5" r="19"/><circle cx="73" cy="57.5" r="19"/><circle cx="50" cy="51" r="11"/><path d="M45.6 55C45.6 73 41.6 85 31.5 95.5H68.5C58.4 85 54.4 73 54.4 55Z"/>',
  '<path d="M50 3C57.6 19.6 69.6 35 87 50 69.6 65 57.6 80.4 50 97 42.4 80.4 30.4 65 13 50 30.4 35 42.4 19.6 50 3Z"/>',
  '<path d="M50 92C46 87.4 6 62 4.6 35 3.6 17.6 15 6.6 28.6 6.6 38.6 6.6 46 12 50 21.6 54 12 61.4 6.6 71.4 6.6 85 6.6 96.4 17.6 95.4 35 94 62 54 87.4 50 92Z"/>',
  '<path d="M50 3C56.5 17.5 71 29 83 40 95 51 98 62 95.5 71 92.5 81.5 82.5 87 72 86 64.5 85.3 58.8 81.4 55.2 76 56.2 84 60 90.5 67 96H33C40 90.5 43.8 84 44.8 76 41.2 81.4 35.5 85.3 28 86 17.5 87 7.5 81.5 4.5 71 2 62 5 51 17 40 29 29 43.5 17.5 50 3Z"/>',
];

// The four suit shapes, drawn once per page
export const SPRITE = '<svg class="sprite" width="0" height="0" aria-hidden="true" focusable="false" style="position:absolute"><defs>\n' +
  SUIT_SHAPES.map((shape, s) => `<symbol id="bh-s${s}" viewBox="0 0 100 100">${shape}</symbol>`).join('\n') + '\n</defs></svg>';

// One suit shape centred on (cx, cy). flip turns it upside down (the lower half of the card).
function pip(s, cx, cy, size, fill, flip = false) {
  const h = size / 2;
  const t = flip ? ` transform="rotate(180 ${cx} ${cy})"` : '';
  return `<use href="#bh-s${s}" x="${cx - h}" y="${cy - h}" width="${size}" height="${size}" fill="${fill}"${t}/>`;
}

// Classic pip layouts for 2..10
const L = 84, C = 125, R = 166;
const PIPS = {
  2: [[C, 80], [C, 270]],
  3: [[C, 80], [C, 175], [C, 270]],
  4: [[L, 80], [R, 80], [L, 270], [R, 270]],
  5: [[L, 80], [R, 80], [C, 175], [L, 270], [R, 270]],
  6: [[L, 80], [R, 80], [L, 175], [R, 175], [L, 270], [R, 270]],
  7: [[L, 80], [R, 80], [C, 127], [L, 175], [R, 175], [L, 270], [R, 270]],
  8: [[L, 80], [R, 80], [C, 127], [L, 175], [R, 175], [C, 223], [L, 270], [R, 270]],
  9: [[L, 80], [R, 80], [L, 143], [R, 143], [C, 175], [L, 207], [R, 207], [L, 270], [R, 270]],
  10: [[L, 80], [R, 80], [C, 111], [L, 143], [R, 143], [L, 207], [R, 207], [C, 239], [L, 270], [R, 270]],
};

// Rank over suit in the top-left corner; it stays inside the left 60 units, so a hand card
// overlapped down to a 22px strip still shows its whole index
function corner(label, s, color) {
  const ten = label === '10';
  return `<text x="33" y="67" text-anchor="middle" font-family="${SERIF}" font-weight="600" font-size="${ten ? 56 : 64}" fill="${color}"` +
    (ten ? ' textLength="52" lengthAdjust="spacingAndGlyphs"' : '') + `>${label}</text>` + pip(s, 33, 97, 34, color);
}

// Court cards: a framed panel with the letter in a classic serif, mirrored like a real
// two-headed court card. The Q♠ has a red frame and says what it costs.
function court(letter, s, color, qs) {
  const frame = qs ? RED : color;
  const wash = qs ? 'rgba(179,18,43,.07)' : s === 2 || (s === 1 && color === RED) ? 'rgba(179,18,43,.045)' : 'rgba(22,24,29,.045)';
  const half = pip(s, 125, 70, 26, color) +
    `<text x="125" y="160" text-anchor="middle" font-family="${SERIF}" font-weight="500" font-size="98" fill="${color}">${letter}</text>`;
  let g = `<rect x="58" y="42" width="134" height="266" rx="9" fill="${wash}" stroke="${frame}" stroke-width="2.2"/>` +
    `<rect x="65.5" y="49.5" width="119" height="251" rx="5" fill="none" stroke="${qs ? RED : GILT}" stroke-width="1.1" opacity="${qs ? 0.55 : 0.9}"/>` +
    half + `<g transform="rotate(180 125 175)">${half}</g>`;
  if (qs) {
    g += `<path d="M76 175H104M146 175H174" stroke="${RED}" stroke-width="1.1" opacity=".55"/>` +
      `<text x="125" y="182" text-anchor="middle" font-family="${SERIF}" font-weight="600" font-size="21" fill="${RED}">13</text>`;
  } else {
    g += `<path d="M76 175H114M136 175H174" stroke="${GILT}" stroke-width="1.1"/><path d="M125 169l6 6-6 6-6-6Z" fill="${GILT}"/>`;
  }
  return g;
}

// A big index only, for cards drawn 34px wide or less (captured points, the last trick)
function mini(label, s, color) {
  const ten = label === '10';
  const one = `<text x="72" y="134" text-anchor="middle" font-family="${SERIF}" font-weight="600" font-size="${ten ? 104 : 124}" fill="${color}"` +
    (ten ? ' textLength="100" lengthAdjust="spacingAndGlyphs"' : '') + `>${label}</text>` + pip(s, 72, 204, 88, color);
  return one + `<g transform="rotate(180 125 175)">${one}</g>`;
}

const cache = new Map();

// The face of a card. options.fourColor: diamonds blue, clubs green. options.mini: big index only.
export function cardSVG(card, { fourColor = false, mini: small = false } = {}) {
  const key = card * 4 + (fourColor ? 1 : 0) + (small ? 2 : 0);
  let svg = cache.get(key);
  if (svg) return svg;
  const s = suitOf(card), r = rankOf(card), label = RANK_LABELS[r];
  const color = suitColor(s, fourColor);
  let body;
  if (small) {
    body = mini(label, s, color);
  } else {
    if (r === 12) body = pip(s, 125, 175, s === 3 ? 118 : 96, color);
    else if (r >= 9) body = court(label, s, color, card === QUEEN_SPADES);
    else body = PIPS[r + 2].map(([x, y]) => pip(s, x, y, r >= 7 ? 42 : 46, color, y > 175)).join('');
    const c = corner(label, s, color);
    body += c + `<g transform="rotate(180 125 175)">${c}</g>`;
  }
  svg = `<svg class="face" viewBox="0 0 250 350" aria-hidden="true" focusable="false">${body}</svg>`;
  cache.set(key, svg);
  return svg;
}
