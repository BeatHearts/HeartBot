// Where everything sits on the table. Pure functions with no DOM, so they can be checked in node.
//
// The table fills the window. Its shape picks a layout:
//   port   phone portrait (and any window narrower than 700px)
//   land   phone landscape: less than 520px tall and wider than tall; the top bar becomes
//          floating buttons in the corners
//   desk   tablets and desktops (700 x 520 and up): the same table, scaled up and centred
// All numbers are px in window coordinates. Seats: 0 you (bottom), 1 left, 2 across, 3 right.
//
// In portrait your hand is as large as the width allows (every card keeps a strip of at least
// 22px), the side seats sit high at the edges, and the trick, 1.3 times as wide as a hand card,
// is centred between the top seat and your hand. Elsewhere the side seats sit beside the trick.

export const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const rad = (deg) => (deg * Math.PI) / 180;

const STRIP = 22.5; // the least visible strip of each card in a full hand (px)
const TRICK = 1.3; // trick card width / hand card width, in portrait

export function layoutMode(W, H) {
  if (H < 520 && W > H) return 'land';
  if (W >= 700 && H >= 520) return 'desk';
  return 'port';
}

// Sizes for each layout. In portrait the hand card width is found later (it depends on the room).
function sizes(mode, W, H) {
  if (mode === 'desk') {
    const cw = Math.round(clamp(Math.min(W / 8, H / 7.6), 84, 112));
    // Seats, names and captions grow with the table, so a big screen doesn't look empty
    const av = Math.round(cw * 0.6);
    const cpw = Math.round(cw * 0.28);
    return {
      barH: 56, cw, av, bw: Math.round(av * 0.6), cpw, capStep: Math.round(cpw * 0.36), nameSize: Math.round(cw * 0.155),
      stepMax: cw * 0.52, maxRot: 6, arcMax: 10, lift: 18, rise: 5, hover: 10, gap: 18,
      tableW: Math.min(W - 40, Math.round(cw * 8.4)), colW: Math.round(cw * 1.75), cap: Math.round(clamp(cw * 0.19, 20, 23)), sideLabel: 'side',
    };
  }
  if (mode === 'land') {
    const cw = Math.round(clamp(H * 0.16, 48, 66));
    return {
      barH: 0, cw, av: 32, bw: 21, cpw: 18, capStep: 6, nameSize: 12,
      stepMax: cw * 0.68, maxRot: 5, arcMax: 6, lift: 12, rise: 4, hover: 8, gap: 6,
      tableW: W, colW: 150, cap: 14, sideLabel: 'side',
    };
  }
  const small = W < 375 || H < 700;
  return {
    barH: 44, cw: Math.round(clamp(Math.min(W * 0.19, H * 0.095), 56, 80)), av: small ? 34 : 38, bw: small ? 20 : 22, cpw: 20, capStep: 7, nameSize: 13,
    stepMax: null, maxRot: 7, arcMax: 8, lift: 14, rise: 4, hover: 0, gap: 6,
    tableW: W, colW: Math.round(clamp(W * 0.25, 86, 104)), cap: 15, sideLabel: 'below',
  };
}

// The fan of your hand: n cards in a flat overlapped row with a gentle arc.
// Returns {cw, ch, step, rotStep, positions: [{x, y, rot}], top, left, right}.
//   cx: centre x; availW: room for the whole fan; bottom: lowest y any card may reach
export function handFan({ n, cw, cx, availW, bottom, stepMax, maxRot, arcMax }) {
  const ch = cw * 1.4;
  const mid = (n - 1) / 2;
  const rotStep = mid > 0 ? Math.min(1.5, maxRot / mid) : 0;
  const outer = rad(rotStep * mid);
  // Half the width of the outermost card once it is turned
  const halfExt = (cw / 2) * Math.cos(outer) + (ch / 2) * Math.sin(outer);
  const step = n > 1 ? Math.min(stepMax, (availW - 2 * halfExt) / (n - 1)) : 0;
  // A circle through the card centres: a turn of rotStep per step
  const radius = rotStep > 0 ? step / rad(rotStep) : Infinity;
  const drop = (d) => (rotStep > 0 ? Math.min(arcMax, radius * (1 - Math.cos(rad(rotStep * Math.abs(d))))) : 0);
  // The centre card's centre, so that the lowest corner of any card is at `bottom`
  let low = ch / 2;
  for (let i = 0; i < n; i++) {
    const d = i - mid;
    const a = rad(rotStep * Math.abs(d));
    low = Math.max(low, drop(d) + (ch / 2) * Math.cos(a) + (cw / 2) * Math.sin(a));
  }
  const y0 = bottom - low;
  const positions = [];
  for (let i = 0; i < n; i++) {
    const d = i - mid;
    positions.push({ x: cx + d * step, y: y0 + drop(d), rot: d * rotStep });
  }
  const width = (n - 1) * step + 2 * halfExt;
  return { cw, ch, step, rotStep, positions, top: y0 - ch / 2, left: cx - width / 2, right: cx + width / 2, y0 };
}

// The widest hand card that still shows `strip` px of each of n cards across availW
export function widestCard({ n = 13, availW, strip = STRIP, maxRot }) {
  const mid = (n - 1) / 2;
  const outer = rad((mid > 0 ? Math.min(1.5, maxRot / mid) : 0) * mid);
  const half = 0.5 * Math.cos(outer) + 0.7 * Math.sin(outer); // half a turned card, per px of width
  return (availW - (n - 1) * strip) / (2 * half);
}

// The four places of the trick around its centre, for trick cards tw wide
function trickPlaces(tw, tcx, tcy) {
  const th = tw * 1.4;
  const dx = Math.round(0.62 * tw);
  const dy = Math.round(0.37 * th);
  return {
    tw, th, dx, dy,
    trick: { x: tcx, y: tcy, w: 2 * dx + tw, h: 2 * dy + th },
    slots: [{ x: tcx, y: tcy + dy }, { x: tcx - dx, y: tcy }, { x: tcx, y: tcy - dy }, { x: tcx + dx, y: tcy }],
    deck: { x: tcx, y: tcy },
  };
}

// Everything the table needs. opts:
//   W, H     window size
//   safe     safe-area insets {t, r, b, l}
//   human    you sit at the bottom (your hand is there); otherwise a bot plays that seat
//   sheet    height of the start sheet over the bottom of the screen (the demo), 0 if none
//   sheetW   width of the start sheet on the right (the demo in phone landscape), 0 if none
//   n        cards in your hand
export function computeLayout({ W, H, safe = { t: 0, r: 0, b: 0, l: 0 }, human = true, sheet = 0, sheetW = 0, n = 13 }) {
  const mode = layoutMode(W, H);
  const z = sizes(mode, W, H);
  const barH = z.barH ? z.barH + safe.t : 0;
  const left0 = (W - z.tableW) / 2 + (mode === 'desk' ? 0 : safe.l);
  const right0 = sheetW ? W - sheetW - 8 : W - (W - z.tableW) / 2 - (mode === 'desk' ? 0 : safe.r);
  const cx = (left0 + right0) / 2;
  const tableTop = barH + (mode === 'land' ? Math.max(safe.t, 4) : mode === 'desk' ? 6 : 4);
  const peek = Math.round(z.av * 0.32); // the fan of backs shows this much above an avatar
  const inset = mode === 'desk' ? 24 : mode === 'land' ? 14 : 11;
  const capGap = mode === 'land' ? 6 : 12;
  const captionH = Math.round(z.cap * 1.3) + 6;
  const across = { x: cx, y: tableTop + peek + z.av / 2, label: 'right', capW: Math.min(160, cx - z.av / 2 - 30 - left0) };
  const acrossBottom = across.y + z.av / 2;

  // Your hand, and your total and points beside it (wide screens) or in a row above it
  const handFor = (cw) => {
    const margin = 4 + (mode === 'desk' ? 0 : Math.max(safe.l, safe.r));
    const availW = mode === 'desk' ? Math.min(W - 2 * margin, z.tableW) : W - 2 * margin;
    const bottom = H - Math.max(safe.b, mode === 'port' ? 0 : 2) - (mode === 'desk' ? 18 : 6);
    const hp = { cw, cx, availW, bottom, stepMax: z.stepMax ?? cw * 0.6, maxRot: z.maxRot, arcMax: z.arcMax };
    const hand = handFan({ n: Math.max(n, 1), ...hp });
    const full = handFan({ ...hp, n: 13 });
    const handTop = full.top - z.lift;
    const besideW = mode === 'desk' ? 150 : 100;
    let you;
    let tableBottom;
    if (full.left - 20 - besideW >= 8 + safe.l && mode !== 'port') {
      // Beside the hand's left edge (table.js keeps it there as the hand shrinks)
      you = { x: hand.left - 20, y: full.top + 18, align: 'right', capW: besideW - 10 };
      tableBottom = handTop - z.gap;
    } else {
      const rowY = handTop - 18;
      you = { x: Math.max(12, safe.l + 10), y: rowY, align: 'left', capW: Math.min(150, W * 0.4) };
      tableBottom = rowY - 16;
    }
    return { hand, hp, handTop, you, tableBottom };
  };

  const base = (cw, h) => ({
    mode, W, H, barH, cw, ch: cw * 1.4, av: z.av, bw: z.bw, cpw: z.cpw, nameSize: z.nameSize, cap: z.cap,
    lift: z.lift, rise: z.rise, hover: z.hover, colW: z.colW, capStep: z.capStep,
    hand: h ? h.hand : null, you: h ? h.you : null, handParams: h ? h.hp : undefined,
    handTop: h ? h.handTop : undefined, handZoneTop: h ? h.handTop - 8 : undefined,
  });

  // ---- Portrait, your game: side seats high at the edges, a big trick in the middle ----
  if (mode === 'port' && human) {
    const sideBlock = z.av + 6 + 2 * (z.nameSize + 4) + 8 + z.cpw * 1.4; // avatar, name, total, points
    const sideY = Math.round(acrossBottom + 8 + peek + z.av / 2);
    const sideBottom = sideY - z.av / 2 + sideBlock;
    // Tries a hand card width: the trick must clear the seats and leave room for its caption
    const fit = (cw, ratio) => {
      const h = handFor(cw);
      const tw = Math.floor(cw * ratio);
      const th = tw * 1.4;
      const dy = Math.round(0.37 * th);
      const lo = Math.max(acrossBottom + 10 + dy + th / 2, sideBottom + 6 + th / 2);
      const hi = h.tableBottom - captionH - capGap - dy - th / 2;
      if (lo > hi) return null;
      // Centred between the top seat and your hand
      const tcy = Math.round(clamp((acrossBottom + h.handTop) / 2, lo, hi));
      return { h, tw, tcy };
    };
    const margin = 4 + Math.max(safe.l, safe.r);
    let cw = Math.floor(Math.min(widestCard({ availW: W - 2 * margin, maxRot: z.maxRot }), W * 0.26, 112));
    let got = null;
    for (const ratio of [TRICK, 1.15]) {
      for (let c = cw; c >= 56 && !got; c--) {
        const f = fit(c, ratio);
        if (f) {
          got = f;
          cw = c;
        }
      }
      if (got) break;
    }
    if (!got) { // a very short window: the smallest hand, and the trick takes what is left
      cw = 56;
      const h = handFor(cw);
      const room = Math.max(60, h.tableBottom - captionH - capGap - (acrossBottom + 10));
      const tw = Math.max(36, Math.floor(room / 1.74 / 1.4));
      got = { h, tw, tcy: Math.round(acrossBottom + 10 + room / 2) };
    }
    const out = base(cw, got.h);
    const t = trickPlaces(got.tw, cx, got.tcy);
    Object.assign(out, t);
    out.caption = { x: cx, y: Math.round(got.tcy + t.dy + t.th / 2 + capGap), w: W - 2 * inset - 8 }; // nothing beside it: the side seats sit higher
    out.fanW = Math.min(W - 28, 660); // the side seats sit above the trick, so a moon fan can use the width
    out.seats = [
      null,
      { x: left0 + inset + z.av / 2, y: sideY, label: 'below', capW: z.colW - 12 },
      across,
      { x: right0 - inset - z.av / 2, y: sideY, label: 'below', capW: z.colW - 12 },
    ];
    return out;
  }

  // ---- Everywhere else: side seats beside the trick ----
  let h = null;
  let tableBottom;
  if (human) {
    h = handFor(z.cw);
    tableBottom = h.tableBottom;
  } else {
    tableBottom = H - sheet - (sheet ? 10 : Math.max(safe.b, 4) + 4);
  }
  const out = base(z.cw, h);
  const seats = [null, null, across, null];
  let regionBottom = tableBottom;
  if (!human) {
    seats[0] = { x: cx, y: tableBottom - z.av / 2 - 2, label: 'right', capW: across.capW };
    regionBottom = seats[0].y - z.av / 2 - peek - 4;
  }
  const colW = z.colW;
  const regionTop = acrossBottom + (mode === 'land' ? 6 : 12);
  // The portrait demo keeps room for a two-line caption above its bottom seat
  const capRoom = mode === 'port' && !human ? captionH + Math.round(z.cap * 1.3) : captionH;
  const regionH = regionBottom - capRoom - regionTop;
  const sideRoom = (right0 - left0) - 2 * colW - 8;
  const tw = Math.max(36, Math.floor(Math.min(z.cw * 1.15, regionH / 1.74 / 1.4, sideRoom / 2.3)));
  const th = tw * 1.4;
  const tcy = Math.round(regionTop + Math.max(0, (regionH - 1.74 * th)) / 2 + 0.87 * th);
  const t = trickPlaces(tw, cx, tcy);
  Object.assign(out, t);
  out.fanW = Math.max(160, sideRoom - 24); // a moon fan stays clear of the side seats

  // Side seats: at the edges of the table, around the height of the trick
  const sideBlock = z.sideLabel === 'below' ? z.av + 6 + 2 * (z.nameSize + 4) + 8 + z.cpw * 1.4 : z.av;
  const sideY = Math.round(clamp(tcy - sideBlock / 2 + z.av / 2, (mode === 'land' ? 52 : tableTop) + z.av / 2 + peek, tableBottom - sideBlock));
  seats[1] = { x: left0 + inset + z.av / 2, y: sideY, label: z.sideLabel, capW: colW - 12 };
  seats[3] = { x: right0 - inset - z.av / 2, y: sideY, label: z.sideLabel, capW: colW - 12 };
  out.seats = seats;

  // The caption under the trick: between the side seats, or across the table once it is below them
  const capY = Math.round(tcy + t.dy + th / 2 + capGap);
  const below = z.sideLabel === 'below' && capY > sideY - z.av / 2 + sideBlock + 4;
  out.caption = { x: cx, y: capY, w: below ? right0 - left0 - 2 * inset : Math.max(160, sideRoom + 8) };
  return out;
}
