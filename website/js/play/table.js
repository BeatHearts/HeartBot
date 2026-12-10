// The table on screen: seats, the trick, captions, the notes by your hand, and every card
// movement (deal, play, sweep, pass). It only shows things: the game loop in game.js decides
// what happens and when.
//
// Seats: 0 you (bottom; a bot in the demo), 1 left, 2 across, 3 right. Each bot seat is an
// avatar with its hand as a small fan of backs behind it, its name and total, and the point
// cards it took this hand as a tiny face-up fan beside it.

import { QUEEN_SPADES, cardLongName, cardPoints, isPenalty } from '../game/cards.js';
import { avatarHTML, nameParts } from '../ui/art.js';
import { computeLayout } from './layout.js';
import { Hand } from './hand.js';
import { fly, drop, poseTransform, finishFlights, cancelFlights, motionMode, play, EASE_OUT, EASE_IN } from './anim.js';
import { plural } from './narrate.js';
import { esc } from '../pages/data.js';

const PLACE = ['your seat', 'left', 'across', 'right'];
const pointsOf = (cards) => cards.reduce((t, c) => t + cardPoints(c), 0);
// Point cards in a captured fan: hearts low to high, then the Q♠ on top
const capOrder = (a, b) => (a === QUEEN_SPADES) - (b === QUEEN_SPADES) || a - b;

export class TableView {
  // root: the .table element. hooks: face(card, mini) -> svg, announce(text), sound(name, opts),
  // tapCentre() (the empty middle of the table was tapped)
  constructor(root, hooks) {
    this.root = root;
    this.hooks = hooks;
    this.seatEls = [0, 1, 2, 3].map((s) => root.querySelector(`.seat[data-seat="${s}"]`));
    this.trickEl = root.querySelector('.tricks');
    this.captionEl = root.querySelector('.caption');
    this.promptEl = root.querySelector('.prompt');
    this.passBtn = root.querySelector('.pass-btn');
    this.youEl = root.querySelector('.you');
    this.noteEl = root.querySelector('.note');
    this.hintEl = root.querySelector('.hint-note');
    this.deckEl = root.querySelector('.deck');
    this.centreEl = root.querySelector('.centre-tap');
    this.probe = root.querySelector('.safe-probe');
    this.hand = new Hand(root.querySelector('.hand'), {
      face: (card) => hooks.face(card),
      nope: (card, text) => hooks.nope?.(card, text),
      lifted: () => hooks.sound?.('tick', { soft: true }),
      laid: () => this.placeYou(),
    });
    for (const el of this.seatEls) {
      el.innerHTML = '<div class="backs" aria-hidden="true"></div><span class="avatar"></span>' +
        '<div class="tag" aria-hidden="true"><span class="name"></span><b class="score num">0</b></div>' +
        '<div class="captured" aria-hidden="true"></div>';
    }
    this.seats = [null, null, null, null];
    this.human = false;
    this.sheet = { h: 0, w: 0 };
    this.counts = [0, 0, 0, 0];
    this.totals = [0, 0, 0, 0];
    this.captured = [[], [], [], []];
    this.taken = [0, 0, 0, 0]; // points taken since the totals were last set
    this.trick = [null, null, null, null]; // per seat: {card, el, jitter}
    this.receivedEls = null; // the cards you got in the pass, face up in the middle: [{card, el}]
    this.L = null;
    this.captionTimer = 0;
    this.noteTimer = 0;
    this.lastShown = null;
    this.onPass = null;
    this.waitingSeat = -1; // the seat whose download the game waits for
    this.loadPct = [0, 0, 0, 0];
    this.gen = 0; // goes up when everything stops, so a stopped game's late steps do nothing
    this.passBtn.addEventListener('click', () => this.onPass?.());
    this.centreEl.addEventListener('click', () => hooks.tapCentre?.());
  }

  // ---- Seats ----

  // seats[s] = {name, mark, tint} for the bots; seats[0] is null when you sit there
  setSeats(seats, human) {
    this.seats = seats;
    this.human = human;
    this.root.classList.toggle('is-human', human);
    seats.forEach((info, s) => {
      const el = this.seatEls[s];
      el.hidden = !info;
      if (!info) return;
      el.querySelector('.avatar').outerHTML = avatarHTML(info.mark, info.tint);
      const [main, tag] = nameParts(info.name); // "(System A)" goes on its own line
      el.querySelector('.name').innerHTML = esc(main) + (tag ? `<span class="name-tag">${esc(tag)}</span>` : '');
      this.label(s);
    });
    this.youEl.hidden = !human;
    this.relayout();
  }

  label(s) {
    const info = this.seats[s];
    if (!info) return;
    const pts = pointsOf(this.captured[s]);
    this.seatEls[s].setAttribute('aria-label',
      `${info.name}, ${PLACE[s]}. ${this.totals[s]} in total, ${plural(pts, 'point')} this hand, ${plural(this.counts[s], 'card')} in hand.`);
  }

  setTotals(scores) {
    this.totals = scores.slice();
    for (let s = 0; s < 4; s++) {
      this.seatEls[s].querySelector('.score').textContent = scores[s];
      this.setTaken(s, 0); // the totals now hold every point taken
      this.label(s);
    }
    this.youEl.querySelector('.score').textContent = scores[0];
  }

  // "12 +5": the points a player has taken this hand, after their total until the hand is scored
  setTaken(s, n) {
    this.taken[s] = n;
    for (const el of s ? [this.seatEls[s]] : [this.seatEls[0], this.youEl]) {
      const score = el.querySelector('.score');
      if (n) score.dataset.taken = n;
      else delete score.dataset.taken;
    }
  }

  // The fan of backs behind a bot's avatar: one back per card it holds
  setCount(s, n) {
    this.counts[s] = n;
    const box = this.seatEls[s].querySelector('.backs');
    if (s === 0 && this.human) {
      box.replaceChildren();
      return;
    }
    const spread = n > 1 ? Math.min(58, 4 + n * 4.2) : 0;
    let html = '';
    for (let i = 0; i < n; i++) {
      const a = n > 1 ? -spread / 2 + (spread * i) / (n - 1) : 0;
      html += `<div class="card back" style="transform:rotate(${a.toFixed(1)}deg)"></div>`;
    }
    box.innerHTML = html;
    this.label(s);
  }

  // A trained bot still downloading: a thin brass ring fills around its avatar (fraction
  // 0..1; null when it is ready)
  setLoading(s, fraction) {
    const el = this.seatEls[s];
    const on = fraction !== null && fraction !== undefined && !el.hidden;
    el.classList.toggle('is-loading', on);
    if (on) el.style.setProperty('--load', fraction.toFixed(3));
    if (on) this.loadPct[s] = Math.round(fraction * 100);
    if (this.waitingSeat === s) this.drawWaiting();
  }

  // The game waits for a bot to download before it can act: say so under the trick
  waitFor(s, name) {
    if (name) {
      this.waitingSeat = s;
      this.waitingName = name;
      this.drawWaiting();
    } else if (this.waitingSeat === s) {
      this.waitingSeat = -1;
      this.caption(null);
    }
  }

  drawWaiting() {
    const s = this.waitingSeat;
    const busy = this.seatEls[s]?.classList.contains('is-loading');
    this.caption(busy ? `Loading ${this.waitingName} · ${this.loadPct[s] || 0}%` : `Loading ${this.waitingName}…`, 0);
  }

  // The brass ring on the seat whose turn it is (-1: nobody). thinking: it breathes
  setActive(s, thinking = false) {
    this.seatEls.forEach((el, i) => {
      el.classList.toggle('is-active', i === s);
      el.classList.toggle('is-thinking', i === s && thinking);
    });
    this.youEl.classList.toggle('is-active', s === 0 && this.human);
  }

  // ---- Layout ----

  setSheet(h, w = 0) {
    this.sheet = { h, w };
    this.relayout();
  }

  safe() {
    const cs = this.probe ? getComputedStyle(this.probe) : null;
    const v = (k) => (cs ? parseFloat(cs[k]) || 0 : 0);
    return { t: v('paddingTop'), r: v('paddingRight'), b: v('paddingBottom'), l: v('paddingLeft') };
  }

  relayout() {
    const W = window.innerWidth;
    const H = window.innerHeight;
    if (!W || !H) return;
    const L = computeLayout({ W, H, safe: this.safe(), human: this.human, sheet: this.sheet.h, sheetW: this.sheet.w, n: this.hand.cards.length || 13 });
    this.L = L;
    const st = this.root.style;
    st.setProperty('--av', `${L.av}px`);
    st.setProperty('--bw', `${L.bw}px`);
    st.setProperty('--cpw', `${L.cpw}px`);
    st.setProperty('--tw', `${L.tw}px`);
    st.setProperty('--name', `${L.nameSize}px`);
    st.setProperty('--cap', `${L.cap}px`);
    this.root.dataset.mode = L.mode;
    document.documentElement.dataset.mode = L.mode;
    L.seats.forEach((p, s) => {
      const el = this.seatEls[s];
      if (!p) return;
      el.style.transform = `translate(${p.x.toFixed(1)}px, ${p.y.toFixed(1)}px)`;
      el.dataset.label = p.label;
      el.dataset.side = s === 1 ? 'left' : s === 3 ? 'right' : 'mid';
      this.layCaptured(s);
    });
    // The trick: each card keeps its little turn and offset
    for (let s = 0; s < 4; s++) {
      const t = this.trick[s];
      if (t) t.el.style.transform = poseTransform(this.slotPose(s, t.jitter), L.tw);
    }
    if (this.receivedEls) {
      const { w, poses } = this.receivedLayout(this.receivedEls.length);
      this.receivedEls.forEach((r, i) => {
        r.el.style.setProperty('--w', `${w}px`);
        r.el.style.transform = poseTransform(poses[i], w);
      });
    }
    const c = L.caption;
    this.captionEl.style.transform = `translate(${(c.x - c.w / 2).toFixed(1)}px, ${c.y.toFixed(1)}px)`;
    this.captionEl.style.width = `${c.w}px`;
    this.promptEl.style.transform = `translate(${(L.trick.x - 150).toFixed(1)}px, ${(L.trick.y).toFixed(1)}px)`;
    this.deckEl.style.transform = poseTransform({ x: L.deck.x, y: L.deck.y, rot: 0 }, L.bw * 1.2);
    this.deckEl.style.setProperty('--w', `${L.bw * 1.2}px`);
    const tr = L.trick;
    this.centreEl.style.transform = `translate(${(tr.x - tr.w / 2).toFixed(1)}px, ${(tr.y - tr.h / 2).toFixed(1)}px)`;
    this.centreEl.style.width = `${tr.w}px`;
    this.centreEl.style.height = `${tr.h}px`;
    if (L.hand) {
      this.hand.setGeometry({ ...L.handParams, lift: L.lift, rise: L.rise, hover: L.hover, zoneTop: L.handZoneTop });
    }
    this.placeYou();
    this.lay = L;
    // Seats glide to new places from now on (not from the corner on the first layout)
    if (!this.placed) requestAnimationFrame(() => { this.placed = true; this.root.classList.add('is-placed'); });
  }

  // Your name, total and points: in a row above your hand, or just left of the hand as it is
  // now, so they stay close as the hand gets shorter
  placeYou() {
    const L = this.L;
    if (!L || !L.you) return;
    const y = this.youEl.style;
    y.top = `${L.you.y}px`;
    if (L.you.align === 'right') {
      const x = this.hand.fan && this.hand.cards.length ? this.hand.fan.left - 20 : L.you.x;
      y.left = 'auto';
      y.right = `${(L.W - x).toFixed(1)}px`;
    } else {
      y.right = 'auto';
      y.left = `${L.you.x}px`;
    }
    this.youEl.dataset.align = L.you.align;
    this.layCaptured(0);
  }

  // A trick card's pose: its seat's place in the trick, plus a small random turn and offset
  slotPose(s, jitter) {
    const p = this.L.slots[s];
    return { x: p.x + jitter.dx, y: p.y + jitter.dy, rot: jitter.rot };
  }

  // Where a seat's cards come from or go to
  seatPose(s) {
    const L = this.L;
    if (s === 0 && this.human) {
      const y = L.you ? L.you.y : L.H - 60;
      const x = L.you ? (L.you.align === 'right' ? L.you.x - 30 : L.you.x + 30) : L.W / 2;
      return { x, y, rot: 0, w: L.cpw * 1.6 };
    }
    const p = L.seats[s];
    return { x: p.x, y: p.y - L.av * 0.25, rot: 0, w: L.bw };
  }

  // ---- Captions, prompts and notes ----

  // One line under the trick for a moment (ms), or until replaced. null clears it.
  caption(text, ms = 1600) {
    clearTimeout(this.captionTimer);
    const el = this.captionEl;
    if (!text) {
      el.classList.remove('is-on');
      return;
    }
    el.textContent = text;
    el.classList.add('is-on');
    if (ms > 0) this.captionTimer = setTimeout(() => el.classList.remove('is-on'), ms);
  }

  // The line in the middle of the table while you pass, and the Pass button under it
  prompt(text, { button = false } = {}) {
    const el = this.promptEl;
    el.hidden = !text;
    if (!text) return;
    el.querySelector('.prompt-text').textContent = text;
    this.passBtn.hidden = !button;
  }

  // A short note just above a card of your hand (the reason it can't be played)
  note(text, card) {
    clearTimeout(this.noteTimer);
    const el = this.noteEl;
    if (!text) {
      el.classList.remove('is-on');
      this.hintEl.classList.remove('is-away');
      return;
    }
    el.textContent = text;
    this.placeNote(el, card);
    el.classList.add('is-on');
    this.hintEl.classList.add('is-away');
    this.noteTimer = setTimeout(() => {
      el.classList.remove('is-on');
      this.hintEl.classList.remove('is-away');
    }, 2200);
  }

  // The hint: a note over the suggested card(s) that stays for the turn. null clears it.
  hintNote(text, card) {
    const el = this.hintEl;
    if (!text) {
      el.classList.remove('is-on');
      return;
    }
    el.textContent = text;
    this.placeNote(el, card);
    el.classList.add('is-on');
  }

  placeNote(el, card) {
    const L = this.L;
    const pose = card !== undefined && card !== null ? this.hand.poseOf(card) : null;
    const x = pose ? pose.x : L.W / 2;
    const top = (this.hand.fan ? this.hand.fan.top : L.handTop) - L.lift - 8;
    el.style.left = '0px';
    el.style.top = '0px';
    const w = el.offsetWidth || 160;
    const h = el.offsetHeight || 30;
    let left = Math.min(L.W - 8 - w, Math.max(8, x - w / 2));
    let y = top - 30;
    // Keep clear of your total and points in the row above the hand: beside them, or above
    if (this.human && !this.youEl.hidden && L.you && L.you.align === 'left') {
      const r = this.youEl.getBoundingClientRect();
      if (left < r.right + 8 && left + w > r.left - 8 && y < r.bottom + 4 && y + h > r.top - 4) {
        if (r.right + 8 + w <= L.W - 8) left = r.right + 8;
        else y = r.top - h - 6;
      }
    }
    el.style.transform = `translate(${left.toFixed(1)}px, ${y.toFixed(1)}px)`;
  }

  // ---- The trick ----

  clearTrick() {
    for (let s = 0; s < 4; s++) {
      const t = this.trick[s];
      if (t) t.el.remove();
      this.trick[s] = null;
    }
  }

  // A trick card at its place (no motion). Returns the element.
  placeTrickCard(s, card, jitter = null) {
    const j = jitter || { dx: (Math.random() * 2 - 1) * 4, dy: (Math.random() * 2 - 1) * 4, rot: (Math.random() * 2 - 1) * 5 };
    const old = this.trick[s];
    if (old) old.el.remove();
    const el = document.createElement('div');
    el.className = 'card tcard';
    el.dataset.card = card;
    el.innerHTML = this.hooks.face(card);
    el.style.transform = poseTransform(this.slotPose(s, j), this.L.tw);
    this.trickEl.append(el);
    this.trick[s] = { card, el, jitter: j };
    // The last trick is on show: this card waits underneath until it goes
    if (this.lastShown) {
      el.style.visibility = 'hidden';
      this.lastShown.under.push(el);
    }
    return el;
  }

  // A card flies from its seat into the trick. Call after state.apply(card).
  // fromHand: you played it. Resolves when it has landed.
  async play(s, card, { fromHand = false, speed = 280 } = {}) {
    const L = this.L;
    const j = { dx: (Math.random() * 2 - 1) * 4, dy: (Math.random() * 2 - 1) * 4, rot: (Math.random() * 2 - 1) * 5 };
    const to = { ...this.slotPose(s, j), w: L.tw };
    let from;
    if (fromHand) {
      from = this.hand.poseOf(card) || to;
      this.hand.removeCard(card);
    } else {
      from = this.seatPose(s);
      this.setCount(s, Math.max(0, this.counts[s] - 1));
    }
    const gen = this.gen;
    const flyer = await fly({ from, to, face: this.hooks.face(card), flip: fromHand ? null : 'toFace', duration: speed, easing: EASE_OUT, flipAt: 0.4 });
    if (gen !== this.gen) return drop(flyer);
    const el = this.placeTrickCard(s, card, j);
    drop(flyer);
    this.hooks.sound?.('place');
    play(el, [{ scale: '1.04' }, { scale: '1' }], { duration: 120, easing: 'ease-out' });
  }

  // The card that takes the trick gets a brass edge
  markWinner(s) {
    this.trick[s]?.el.classList.add('is-win');
    // The Q♠ glows red while the trick waits to be swept
    for (const t of this.trick) if (t && t.card === QUEEN_SPADES) t.el.classList.add('is-queen');
  }

  // The four cards slide together toward the winner, shrink, and go into the pile
  async sweep(trick) {
    const w = trick.winner;
    const target = this.seatPose(w);
    const L = this.L;
    const jobs = [];
    for (let s = 0; s < 4; s++) {
      const t = this.trick[s];
      if (!t) continue;
      const el = t.el;
      if (motionMode() === 'off') continue;
      if (t.card === QUEEN_SPADES) el.classList.add('is-queen');
      const from = el.style.transform;
      const to = poseTransform({ x: target.x, y: target.y, rot: t.jitter.rot * 0.5 }, L.tw, 0.42);
      if (motionMode() === 'reduced') {
        jobs.push(el.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 120, fill: 'forwards' }).finished.catch(() => {}));
      } else {
        jobs.push(el.animate([{ transform: from, opacity: 1 }, { opacity: 1, offset: 0.65 }, { transform: to, opacity: 0 }],
          { duration: 320, easing: EASE_IN, fill: 'forwards' }).finished.catch(() => {}));
      }
    }
    this.hooks.sound?.('sweep');
    const gen = this.gen;
    await Promise.all(jobs);
    if (gen === this.gen) this.clearTrick();
  }

  // ---- Captured points ----

  clearCaptured() {
    for (let s = 0; s < 4; s++) {
      this.captured[s] = [];
      this.capturedEl(s).replaceChildren();
      this.setTaken(s, 0);
      this.label(s);
    }
  }

  capturedEl(s) {
    return s === 0 && this.human ? this.youEl.querySelector('.captured') : this.seatEls[s].querySelector('.captured');
  }

  // Point cards appear in the winner's fan
  addCaptured(s, cards, animate = true) {
    const pts = cards.filter(isPenalty);
    if (!pts.length) return;
    this.captured[s] = [...this.captured[s], ...pts].sort(capOrder);
    this.setTaken(s, this.taken[s] + pointsOf(pts));
    const box = this.capturedEl(s);
    const fresh = new Set(pts);
    box.replaceChildren(...this.captured[s].map((c) => {
      const el = document.createElement('div');
      el.className = 'card mini';
      el.innerHTML = this.hooks.face(c, true);
      if (animate && fresh.has(c)) el.classList.add('is-fresh');
      return el;
    }));
    this.layCaptured(s);
    if (animate && motionMode() === 'full') {
      for (const el of box.querySelectorAll('.is-fresh')) {
        el.animate([{ opacity: 0, translate: '0 -6px' }, { opacity: 1, translate: '0 0' }], { duration: 220, easing: EASE_OUT });
      }
    }
    this.label(s);
  }

  layCaptured(s) {
    const L = this.L;
    if (!L) return;
    const box = this.capturedEl(s);
    const n = this.captured[s].length;
    const capW = s === 0 && this.human ? (L.you ? L.you.capW : 120) : L.seats[s] ? L.seats[s].capW : 120;
    const step = n > 1 ? Math.min(L.capStep, (capW - L.cpw) / (n - 1)) : 0;
    box.style.width = n ? `${((n - 1) * step + L.cpw).toFixed(1)}px` : '0px';
    [...box.children].forEach((el, i) => { el.style.transform = `translateX(${(i * step).toFixed(1)}px)`; });
  }

  // A moon shot: the shooter's 14 point cards gather in the middle of the table in a wide fan,
  // hearts low to high and the Q♠ last. It stays until the next deal.
  async moon(s) {
    this.clearMoon();
    const L = this.L;
    const cards = this.captured[s].slice();
    const n = cards.length;
    if (!n) return;
    const box = this.capturedEl(s);
    const r = box.getBoundingClientRect();
    const from = { x: r.left + r.width / 2, y: r.top + r.height / 2, rot: 0 };
    // One row when the cards stay readable, else two rows (a narrow gap between the side seats)
    const room = L.fanW || Math.min(L.W - 28, 660);
    const fitW = (k) => Math.round(Math.min(L.tw * 0.9, room / (1 + (k - 1) * 0.42)));
    const rows = fitW(n) >= 48 ? 1 : 2;
    const per = Math.ceil(n / rows);
    const w = fitW(per);
    const step = w * 0.42;
    const full = motionMode() === 'full';
    this.moonEls = cards.map((c, i) => {
      const row = Math.floor(i / per);
      const count = row < rows - 1 ? per : n - row * per;
      const d = i - row * per - (count - 1) / 2;
      const dy = rows === 1 ? 0 : (row - 0.5) * 0.6 * w * 1.4;
      const pose = { x: L.trick.x + d * step, y: L.trick.y + dy + 0.5 * d * d, rot: d * 2 };
      const el = document.createElement('div');
      el.className = 'card tcard is-mooncard';
      el.style.setProperty('--w', `${w}px`);
      el.innerHTML = this.hooks.face(c);
      el.style.transform = poseTransform(pose, w);
      this.trickEl.append(el);
      if (full) {
        el.animate([{ transform: poseTransform(from, w, L.cpw / w), opacity: 0.4 }, { transform: el.style.transform, opacity: 1 }],
          { duration: 460, delay: i * 24, easing: EASE_OUT, fill: 'backwards' });
      } else if (motionMode() === 'reduced') {
        el.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 160 });
      }
      return el;
    });
    box.style.visibility = 'hidden';
    this.moonBox = box;
    this.hooks.sound?.('sweep');
    await new Promise((res) => setTimeout(res, motionMode() === 'off' ? 0 : 1500));
  }

  // A sheet whose top edge is at `top` would cut through the moon fan: clear the fan instead
  moonCut(top) {
    if (!this.moonEls) return;
    const bottom = Math.max(...this.moonEls.map((el) => el.getBoundingClientRect().bottom));
    if (bottom > top) this.clearMoon();
  }

  clearMoon() {
    for (const el of this.moonEls || []) el.remove();
    this.moonEls = null;
    if (this.moonBox) this.moonBox.style.visibility = '';
    this.moonBox = null;
  }

  // ---- The deal ----

  // Cards fly from a deck in the middle to each seat in turn, 13 rounds. Your cards turn face
  // up as they land in your sorted hand. A tap skips it (skipDeal).
  async deal(state) {
    this.clearMoon();
    this.clearReceived();
    this.clearTrick();
    this.clearCaptured();
    const hand = this.human ? state.hand(0) : [];
    for (let s = 0; s < 4; s++) this.setCount(s, 0);
    this.hand.setCards(hand, new Set(hand));
    this.relayout();
    if (motionMode() !== 'full') {
      this.finishDeal(state);
      return;
    }
    const L = this.L;
    const deck = { x: L.deck.x, y: L.deck.y, rot: 0, w: L.bw * 1.2 };
    this.deckEl.hidden = false;
    this.dealing = true;
    const gen = this.gen;
    const order = this.hand.cards.slice();
    const counts = [0, 0, 0, 0];
    const jobs = [];
    for (let k = 0; k < 52; k++) {
      const s = (1 + k) % 4; // left first, then across, right and you
      const i = Math.floor(k / 4);
      const delay = k * 18;
      // The riffle plays as the deal starts (game.js); then a quiet flick once a round
      const flick = k % 4 === 3;
      if (s === 0 && this.human) {
        const card = order[i];
        const to = { ...this.hand.poseOf(card), w: L.cw };
        jobs.push(fly({ from: deck, to, face: this.hooks.face(card), flip: 'toFace', flipAt: 0.7, duration: 180, delay }).then((el) => {
          drop(el);
          if (gen !== this.gen) return;
          this.hand.buttonOf(card)?.classList.remove('is-coming');
          if (this.dealing && flick) this.hooks.sound?.('flick');
        }));
      } else {
        const to = this.seatPose(s);
        jobs.push(fly({ from: deck, to: { ...to, w: L.bw }, duration: 180, delay }).then((el) => {
          counts[s]++;
          if (this.dealing && gen === this.gen) {
            this.setCount(s, counts[s]);
            if (flick) this.hooks.sound?.('flick');
          }
          drop(el);
        }));
      }
    }
    await Promise.all(jobs);
    if (gen !== this.gen) return;
    this.dealing = false;
    this.deckEl.hidden = true;
    this.finishDeal(state);
  }

  finishDeal(state) {
    this.deckEl.hidden = true;
    for (let s = 0; s < 4; s++) this.setCount(s, state.handSize(s));
    if (this.human) this.hand.setCards(state.hand(0));
  }

  skipDeal() {
    if (!this.dealing) return;
    this.dealing = false;
    finishFlights();
  }

  // ---- Passing ----

  // Once everyone has passed, all twelve cards change hands in one movement: your 3 (mine)
  // slide to the seat that gets them and turn face down, each bot's 3 backs slide on, and your
  // 3 new cards slide in from the giver and turn face up. senders: bot seats whose cards fly.
  async exchange(state, dir, senders, mine = null) {
    const L = this.L;
    const gen = this.gen;
    const jobs = [];
    if (mine && this.human) {
      const target = this.seatPose(dir);
      const from = mine.map((c) => this.hand.poseOf(c));
      mine.forEach((c, i) => {
        if (!from[i]) return;
        jobs.push(fly({
          from: from[i], to: { ...target, w: from[i].w }, face: this.hooks.face(c), flip: 'toBack', flipAt: 0.35,
          endScale: target.w / from[i].w, duration: 380, delay: i * 40, easing: EASE_OUT,
        }).then(drop));
      });
    }
    const starts = senders.map((from) => this.seatPose(from));
    senders.forEach((from) => { if (from !== 0 || !this.human) this.setCount(from, 10); });
    senders.forEach((from, k) => {
      const to = (from + dir) % 4;
      if (to === 0 && this.human) return; // your new cards are below
      const target = this.seatPose(to);
      for (let i = 0; i < 3; i++) {
        jobs.push(fly({ from: starts[k], to: { ...target, w: L.bw }, duration: 360, delay: i * 40, easing: EASE_OUT }).then(drop));
      }
    });
    let received = [];
    if (this.human) {
      // The cards you get land face up in the middle of the table; takeReceived puts them in your hand
      received = state.received(0);
      const from = this.seatPose((4 - dir) % 4);
      this.hand.setCards(state.hand(0).filter((c) => !received.includes(c)));
      const { w, poses } = this.receivedLayout(received.length);
      this.receivedEls = received.map((c, i) => {
        const el = document.createElement('div');
        el.className = 'card tcard';
        el.innerHTML = this.hooks.face(c);
        el.style.setProperty('--w', `${w}px`);
        el.style.transform = poseTransform(poses[i], w);
        el.style.visibility = 'hidden'; // until its flight lands
        this.trickEl.append(el);
        jobs.push(fly({ from, to: { ...poses[i], w }, face: this.hooks.face(c), flip: 'toFace', flipAt: 0.5, duration: 420, delay: 60 + i * 60, easing: EASE_OUT }).then((f) => {
          drop(f);
          el.style.visibility = '';
        }));
        return { card: c, el };
      });
    }
    if (jobs.length) this.hooks.sound?.('place', { soft: true });
    await Promise.all(jobs);
    if (gen !== this.gen) return received;
    for (let seat = 0; seat < 4; seat++) if (seat !== 0 || !this.human) this.setCount(seat, state.handSize(seat));
    return received;
  }

  // The n cards you got, side by side in the middle of the table: trick-card size, or smaller
  // where that row would not fit between the side seats
  receivedLayout(n) {
    const L = this.L;
    const room = L.fanW || Math.min(L.W - 28, 660);
    const w = Math.min(L.tw, room / (n + (n - 1) * 0.12));
    const poses = Array.from({ length: n }, (_, i) => ({ x: L.trick.x + (i - (n - 1) / 2) * w * 1.12, y: L.trick.y, rot: 0 }));
    return { w, poses };
  }

  // The cards you got go from the middle of the table into your hand, marked as new
  async takeReceived(state) {
    const shown = this.receivedEls;
    if (!shown) return;
    this.receivedEls = null;
    const L = this.L;
    const gen = this.gen;
    const cards = shown.map((r) => r.card);
    const { w, poses } = this.receivedLayout(shown.length);
    this.hand.setCards(state.hand(0), new Set(cards));
    this.hand.markNew(cards);
    this.hooks.sound?.('place', { soft: true });
    await Promise.all(shown.map(({ card, el }, i) => {
      const from = { ...poses[i], w };
      el.remove();
      return fly({ from, to: { ...this.hand.poseOf(card), w: L.cw }, face: this.hooks.face(card), duration: 380, delay: i * 40, easing: EASE_OUT }).then((f) => {
        drop(f);
        if (gen === this.gen) this.hand.buttonOf(card)?.classList.remove('is-coming');
      });
    }));
    if (gen === this.gen) this.hand.setCards(state.hand(0));
  }

  clearReceived() {
    for (const r of this.receivedEls || []) r.el.remove();
    this.receivedEls = null;
  }

  // Resolves after ms, or sooner at a tap, click or key press
  pauseFor(ms) {
    if (ms <= 0) return Promise.resolve();
    return new Promise((resolve) => {
      const end = () => {
        clearTimeout(timer);
        document.removeEventListener('pointerdown', end, true);
        document.removeEventListener('keydown', end, true);
        resolve();
      };
      const timer = setTimeout(end, ms);
      document.addEventListener('pointerdown', end, true);
      document.addEventListener('keydown', end, true);
    });
  }

  // ---- The last trick ----

  // The last four cards in their places for 2 seconds, or until a tap
  showLast(trick) {
    // The tap (or key) that put it away doesn't bring it back
    if (!trick || this.lastShown || performance.now() - (this.lastClosed || 0) < 400) return false;
    const saved = this.trick.map((t) => t);
    for (const t of saved) if (t) t.el.style.visibility = 'hidden';
    const els = trick.plays.map((p) => {
      const el = document.createElement('div');
      el.className = `card tcard is-last${p.seat === trick.winner ? ' is-win' : ''}`;
      el.innerHTML = this.hooks.face(p.card);
      el.style.transform = poseTransform(this.slotPose(p.seat, { dx: 0, dy: 0, rot: 0 }), this.L.tw);
      this.trickEl.append(el);
      if (motionMode() === 'full') el.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 140 });
      return el;
    });
    const end = () => {
      if (!this.lastShown) return;
      clearTimeout(this.lastShown.timer);
      document.removeEventListener('pointerdown', end, true);
      document.removeEventListener('keydown', end, true);
      for (const el of els) el.remove();
      for (const t of saved) if (t) t.el.style.visibility = '';
      for (const el of this.lastShown.under) el.style.visibility = '';
      this.lastShown = null;
      this.lastClosed = performance.now();
      this.caption(null);
      this.hooks.shown?.(false);
    };
    const names = (s) => (s === 0 && this.human ? 'You' : this.seats[s]?.name || '');
    this.caption(`Last trick · ${names(trick.winner)} took it${trick.points ? ` · +${trick.points}` : ''}`, 0);
    this.hooks.announce?.(`Last trick: ${trick.plays.map((p) => `${names(p.seat)}, ${cardLongName(p.card)}`).join('; ')}. ${names(trick.winner)} took it.`);
    this.lastShown = { timer: setTimeout(end, 2000), under: [] };
    this.hooks.shown?.(true); // the game waits while it shows
    setTimeout(() => {
      document.addEventListener('pointerdown', end, true);
      document.addEventListener('keydown', end, true);
    }, 0);
    return true;
  }

  // ---- Everything at once, from the state (resume, a new layout) ----

  sync(state, scores) {
    this.clearMoon();
    this.clearReceived();
    this.clearTrick();
    this.clearCaptured();
    this.setTotals(scores);
    for (let s = 0; s < 4; s++) this.setCount(s, state ? state.handSize(s) : 0);
    this.hand.setCards(this.human && state ? state.hand(0) : []);
    this.relayout();
    if (!state) return;
    for (let t = 0; t < state.numTricksDone; t++) {
      const trick = state.trick(t);
      this.addCaptured(trick.winner, trick.plays.map((p) => p.card), false);
    }
    const cur = state.currentTrick();
    if (cur) for (const p of cur.plays) this.placeTrickCard(p.seat, p.card);
  }

  // Redraws every face (the four-colour setting)
  redrawFaces() {
    this.hand.redrawFaces();
    for (const t of this.trick) if (t) t.el.innerHTML = this.hooks.face(t.card);
    for (let s = 0; s < 4; s++) {
      const box = this.capturedEl(s);
      [...box.children].forEach((el, i) => { el.innerHTML = this.hooks.face(this.captured[s][i], true); });
    }
  }

  stopAll() {
    this.gen++;
    this.waitingSeat = -1;
    this.clearMoon();
    this.clearReceived();
    cancelFlights();
    this.dealing = false;
    this.deckEl.hidden = true;
    this.caption(null);
    this.note(null);
    this.hintNote(null);
    this.prompt(null);
    this.setActive(-1);
  }
}

export { esc };
