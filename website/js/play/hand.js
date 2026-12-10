// Your hand: a fan of card buttons with touch, mouse and keyboard input.
//
// Each card is <button class="hcard"><span class="card">face</span></button>. The button holds
// the card's place in the fan; the inner card does the lift, the shake and the glow. Pointer
// input is hit-tested here against the cards as they are drawn (turned, lifted), so a lifted
// card can be tapped anywhere on its visible face and a hover never flickers.
//
// Touch: tap a playable card to lift it, tap it again to play it, or drag it up past the top
// of the hand and let go. Mouse: hover lifts a playable card, a click plays it. Keys: arrows
// move across the cards, Enter or Space plays (or picks, while passing).
//
// Modes: 'idle' (not your turn), 'play' (pick a legal card), 'pass' (pick 3 cards). While the
// bots play (early), a tap lifts a card quietly; on your turn it stays up if it is legal, and
// one more tap plays it. Only real rule errors shake the card and say why.

import { sortHand } from '../ui/card-art.js';
import { handFan, clamp } from './layout.js';
import { cardAria, reasonShort, plural } from './narrate.js';
import { motionMode, EASE_OUT, SPRING } from './anim.js';

export const CANCELLED = Symbol('cancelled');
const DRAG_START = 8; // px of movement before a press becomes a drag

export class Hand {
  // el: the .hand element. hooks: face(card) -> svg, note(text, card), nope(card), lifted(card)
  constructor(el, hooks) {
    this.el = el;
    this.hooks = hooks;
    this.cards = []; // display order
    this.buttons = new Map(); // card -> button
    this.poses = new Map(); // card -> {x, y, rot}: its place in the fan
    this.geo = null;
    this.mode = 'idle';
    this.state = null;
    this.picked = [];
    this.lifted = null; // the card a first tap lifted
    this.hover = null;
    this.press = null; // the pointer that is down on a card
    this.waiting = null; // {resolve, reject} while a play or a pass is awaited
    this.onPicks = null;
    this.hint = new Set();
    this.fresh = new Set(); // cards just received (brass edge until your first play)
    this.dragPose = null; // where a dragged card was let go
    this.early = false; // the bots are playing: a tap lifts a card to play when your turn comes
    this.held = new Set(); // cards you passed: they stay up until they leave your hand

    el.addEventListener('pointerdown', (e) => this.down(e));
    el.addEventListener('pointermove', (e) => this.move(e));
    el.addEventListener('pointerup', (e) => this.up(e));
    el.addEventListener('pointercancel', () => this.cancelPress());
    el.addEventListener('pointerleave', (e) => { if (!this.press && e.pointerType === 'mouse') this.setHover(null); });
    el.addEventListener('lostpointercapture', () => { if (this.press?.dragging) this.cancelPress(); });
    el.addEventListener('keydown', (e) => this.key(e));
    // Assistive tech activates a button directly with a click (no pointer events)
    el.addEventListener('click', (e) => {
      const b = e.target.closest('button.hcard');
      if (b && e.detail === 0) this.activate(+b.dataset.card, 'key');
    });
    el.addEventListener('focusin', (e) => {
      const b = e.target.closest('button.hcard');
      if (b) this.rove(b);
    });
    document.addEventListener('pointerdown', (e) => {
      if (this.lifted !== null && !el.contains(e.target)) this.lift(null);
    });
  }

  // ---- Geometry ----

  // g: {cw, cx, availW, bottom, stepMax, maxRot, arcMax, lift, rise, hover, zoneTop}
  setGeometry(g) {
    this.geo = g;
    this.layout();
  }

  layout() {
    const g = this.geo;
    if (!g) return;
    const n = this.cards.length;
    const fan = handFan({ n: Math.max(1, n), cw: g.cw, cx: g.cx, availW: g.availW, bottom: g.bottom, stepMax: g.stepMax, maxRot: g.maxRot, arcMax: g.arcMax });
    this.fan = fan;
    const st = this.el.style;
    st.setProperty('--cw', `${g.cw}px`);
    st.setProperty('--lift', `${g.lift}px`);
    st.setProperty('--rise', `${g.rise}px`);
    st.setProperty('--hover', `${g.hover}px`);
    st.top = `${g.zoneTop}px`;
    this.cards.forEach((card, i) => {
      const p = fan.positions[i];
      this.poses.set(card, p);
      const b = this.buttons.get(card);
      b.style.transform = this.restTransform(p);
      b.style.zIndex = String(i + 1);
    });
    this.el.setAttribute('aria-label', `Your hand, ${plural(n, 'card')}`);
    this.hooks.laid?.();
  }

  restTransform(p) {
    const g = this.geo;
    return `translate(${(p.x - g.cw / 2).toFixed(1)}px, ${(p.y - g.cw * 0.7 - g.zoneTop).toFixed(1)}px) rotate(${p.rot.toFixed(2)}deg)`;
  }

  // How high a card stands now (px), for hit-testing
  upOf(card) {
    const b = this.buttons.get(card);
    const g = this.geo;
    if (!b || !g) return 0;
    if (b.classList.contains('is-lift')) return g.lift;
    if (b.classList.contains('is-hover')) return Math.max(g.hover, b.classList.contains('is-rise') ? g.rise : 0);
    if (b.classList.contains('is-rise')) return g.rise;
    return 0;
  }

  // The top-most card under a point, using each card as drawn (turned and lifted). A lifted
  // card also keeps the strip it rose from, so a hover never flickers.
  hit(x, y) {
    const g = this.geo;
    if (!g) return null;
    const hw = g.cw / 2;
    const hh = g.cw * 0.7;
    for (let i = this.cards.length - 1; i >= 0; i--) {
      const card = this.cards[i];
      const b = this.buttons.get(card);
      if (b.classList.contains('is-coming')) continue;
      const p = this.poses.get(card);
      const r = (p.rot * Math.PI) / 180;
      const dx = x - p.x;
      const dy = y - p.y;
      const lx = dx * Math.cos(r) + dy * Math.sin(r);
      const ly = -dx * Math.sin(r) + dy * Math.cos(r);
      if (Math.abs(lx) <= hw && ly <= hh && ly >= -hh - this.upOf(card)) return card;
    }
    return null;
  }

  // Where a card is drawn now: centre, rotation and width (for the flight that plays it)
  poseOf(card) {
    if (this.dragPose && this.dragPose.card === card) return this.dragPose;
    const p = this.poses.get(card);
    const g = this.geo;
    if (!p || !g) return null;
    const up = this.upOf(card);
    const r = (p.rot * Math.PI) / 180;
    return { x: p.x + Math.sin(r) * up, y: p.y - Math.cos(r) * up, rot: p.rot, w: g.cw };
  }

  // ---- Cards ----

  // Shows these cards (any order). hidden: cards that keep their place but stay invisible
  // until a flight lands on them.
  setCards(cards, hidden = null) {
    const order = sortHand(cards);
    const keep = new Set(order);
    for (const [card, b] of this.buttons) {
      if (!keep.has(card)) {
        b.remove();
        this.buttons.delete(card);
        this.poses.delete(card);
      }
    }
    for (const card of order) {
      let b = this.buttons.get(card);
      if (!b) {
        b = this.makeButton(card);
        this.buttons.set(card, b);
        this.el.append(b);
      }
      b.classList.toggle('is-coming', !!hidden && hidden.has(card));
    }
    // Keep the DOM in display order, so focus order and stacking follow the fan
    order.forEach((card) => this.el.append(this.buttons.get(card)));
    this.cards = order;
    for (const card of [...this.fresh]) if (!keep.has(card)) this.fresh.delete(card);
    for (const card of [...this.held]) if (!keep.has(card)) this.held.delete(card);
    if (!keep.has(this.lifted)) this.lifted = null;
    this.layout();
    this.refresh();
  }

  makeButton(card) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'hcard is-new-el';
    b.dataset.card = card;
    b.tabIndex = -1;
    b.setAttribute('aria-label', cardAria(card));
    b.innerHTML = `<span class="card">${this.hooks.face(card)}</span>`;
    requestAnimationFrame(() => requestAnimationFrame(() => b.classList.remove('is-new-el')));
    return b;
  }

  redrawFaces() {
    for (const [card, b] of this.buttons) b.firstElementChild.innerHTML = this.hooks.face(card);
  }

  // Classes and labels for the current mode
  refresh() {
    const { mode, state } = this;
    let firstPlayable = null;
    for (const card of this.cards) {
      const b = this.buttons.get(card);
      const legal = mode === 'play' && state.isLegal(card);
      const blocked = mode === 'play' && !legal;
      const picked = mode === 'pass' && this.picked.includes(card);
      const chosen = (mode === 'play' || (mode === 'idle' && this.early)) && this.lifted === card;
      b.classList.toggle('is-rise', legal);
      b.classList.toggle('is-dim', blocked);
      b.classList.toggle('is-lift', picked || chosen || this.held.has(card));
      b.classList.toggle('is-new', this.fresh.has(card));
      b.classList.toggle('is-hint', this.hint.has(card));
      if (blocked) b.setAttribute('aria-disabled', 'true');
      else b.removeAttribute('aria-disabled');
      if (mode === 'pass') b.setAttribute('aria-pressed', String(picked));
      else b.removeAttribute('aria-pressed');
      const extra = (this.fresh.has(card) ? ', just received' : '') + (this.hint.has(card) ? ', suggested' : '');
      b.setAttribute('aria-label', cardAria(card) + extra);
      if (legal && firstPlayable === null) firstPlayable = b;
    }
    if (this.hover !== null && !this.canHover(this.hover)) this.setHover(null);
    this.el.classList.toggle('is-active', mode !== 'idle');
    const current = [...this.buttons.values()].find((x) => x.tabIndex === 0);
    this.rove(current || firstPlayable || this.buttons.get(this.cards[0]) || null, false);
  }

  rove(target, focus = false) {
    for (const b of this.buttons.values()) b.tabIndex = b === target ? 0 : -1;
    if (target && focus) target.focus({ preventScroll: true });
  }

  // Focuses your hand (the first playable card, or the card that has the roving stop)
  focus() {
    const b = [...this.buttons.values()].find((x) => x.tabIndex === 0) || this.buttons.get(this.cards[0]);
    if (b) b.focus({ preventScroll: true });
  }

  canHover(card) {
    if (this.mode === 'pass') return true;
    return this.mode === 'play' && !!this.state && this.state.isLegal(card);
  }

  setHover(card) {
    if (card !== null && !this.canHover(card)) card = null;
    if (this.hover === card) return;
    if (this.hover !== null) this.buttons.get(this.hover)?.classList.remove('is-hover');
    this.hover = card;
    if (card !== null) this.buttons.get(card)?.classList.add('is-hover');
    this.el.style.cursor = card !== null ? 'pointer' : '';
  }

  lift(card, quiet = false) {
    this.lifted = card;
    for (const [c, b] of this.buttons) b.classList.toggle('is-lift', this.mode === 'pass' ? this.picked.includes(c) : c === card);
    if (card !== null && !quiet) this.hooks.lifted?.(card);
  }

  // While the bots play (on), a tap lifts a card early; off drops it back
  setEarly(on) {
    this.early = on;
    if (!on && this.mode === 'idle' && this.lifted !== null) this.lift(null);
  }

  buttonOf(card) { return this.buttons.get(card) || null; }

  // ---- Waiting for you ----

  askPlay(state) {
    const early = this.mode === 'idle' ? this.lifted : null;
    this.cancel();
    this.mode = 'play';
    this.state = state;
    // A card lifted early stays up if it can be played now (one more tap plays it); else it drops back
    this.lifted = early !== null && state.isLegal(early) ? early : null;
    this.refresh();
    return new Promise((resolve, reject) => { this.waiting = { resolve, reject }; });
  }

  askPass(state, onPicks) {
    this.cancel();
    this.mode = 'pass';
    this.state = state;
    this.picked = [];
    this.onPicks = onPicks;
    this.refresh();
    onPicks?.(this.picked);
    return new Promise((resolve, reject) => { this.waiting = { resolve, reject }; });
  }

  confirmPass() {
    if (this.mode !== 'pass' || this.picked.length !== 3) return false;
    const cards = this.picked.slice();
    this.held = new Set(cards); // up until the exchange takes them (a bot may still be downloading)
    this.finish(cards);
    return true;
  }

  // Picks exactly these cards for passing (the debug hooks)
  setPicks(cards) {
    if (this.mode !== 'pass') return false;
    this.picked = cards.filter((c) => this.buttons.has(c)).slice(0, 3);
    this.refresh();
    this.onPicks?.(this.picked);
    return true;
  }

  finish(value) {
    const w = this.waiting;
    this.waiting = null;
    this.mode = 'idle';
    this.lifted = null;
    this.picked = [];
    this.onPicks = null;
    this.hint.clear();
    this.setHover(null);
    this.refresh();
    w?.resolve(value);
  }

  cancel() {
    const w = this.waiting;
    this.waiting = null;
    this.mode = 'idle';
    this.lifted = null;
    this.picked = [];
    this.held.clear();
    this.onPicks = null;
    this.hint.clear();
    this.cancelPress();
    this.setHover(null);
    this.refresh();
    w?.reject(CANCELLED);
  }

  // A tap, a click or Enter on a card. how: 'touch' (a first tap only lifts), 'mouse' or 'key'
  activate(card, how) {
    const b = this.buttons.get(card);
    if (!b || b.classList.contains('is-coming')) return;
    if (this.mode === 'pass') {
      const i = this.picked.indexOf(card);
      if (i >= 0) this.picked.splice(i, 1);
      else if (this.picked.length >= 3) {
        this.nope(card, 'Pass exactly 3 cards. Tap one to put it back.');
        return;
      } else this.picked.push(card);
      this.refresh();
      this.onPicks?.(this.picked);
      return;
    }
    if (this.mode === 'play') {
      if (!this.state.isLegal(card)) {
        this.nope(card, reasonShort(this.state, card, 0));
        return;
      }
      if (how === 'touch' && this.lifted !== card) {
        this.lift(card);
        return;
      }
      this.finish(card);
      return;
    }
    // Not your turn yet: the card lifts quietly, ready for your turn (a second tap drops it)
    if (this.early) this.lift(this.lifted === card ? null : card, true);
  }

  // A small shake and the reason, by the card
  nope(card, text) {
    const b = this.buttons.get(card);
    if (b && motionMode() === 'full') {
      b.firstElementChild.animate([
        { transform: 'translateX(0)' }, { transform: 'translateX(-5px)' }, { transform: 'translateX(5px)' },
        { transform: 'translateX(-4px)' }, { transform: 'translateX(3px)' }, { transform: 'translateX(0)' },
      ], { duration: 180, easing: 'linear' });
    }
    this.hooks.nope?.(card, text);
  }

  // ---- Pointer input ----

  down(e) {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    if (this.press) return;
    const card = this.hit(e.clientX, e.clientY);
    if (card === null) {
      if (this.lifted !== null) this.lift(null);
      return;
    }
    e.preventDefault(); // no text selection, no focus change on mouse down
    this.press = {
      id: e.pointerId, card, type: e.pointerType || 'mouse', x0: e.clientX, y0: e.clientY,
      x: e.clientX, y: e.clientY, t: e.timeStamp, vx: 0, lean: 0, dragging: false,
    };
    try { this.el.setPointerCapture(e.pointerId); } catch { /* not capturable */ }
  }

  move(e) {
    const p = this.press;
    if (!p) {
      if (e.pointerType === 'mouse') this.setHover(this.hit(e.clientX, e.clientY));
      return;
    }
    if (e.pointerId !== p.id) return;
    const dt = Math.max(1, e.timeStamp - p.t);
    const inst = (e.clientX - p.x) / dt;
    p.vx = 0.6 * p.vx + 0.4 * inst;
    p.x = e.clientX;
    p.y = e.clientY;
    p.t = e.timeStamp;
    if (!p.dragging) {
      const far = Math.hypot(p.x - p.x0, p.y - p.y0) > DRAG_START;
      if (!far || this.mode !== 'play' || !this.state.isLegal(p.card)) return;
      this.startDrag(p);
    }
  }

  up(e) {
    const p = this.press;
    if (!p || e.pointerId !== p.id) return;
    this.press = null;
    if (p.dragging) {
      this.endDrag(p, e.clientY < this.dropLine());
      return;
    }
    if (Math.hypot(e.clientX - p.x0, e.clientY - p.y0) > DRAG_START * 2) return; // a slide, not a tap
    this.activate(p.card, p.type === 'mouse' ? 'mouse' : 'touch');
  }

  cancelPress() {
    const p = this.press;
    this.press = null;
    if (p && p.dragging) this.endDrag(p, false);
  }

  // Let go above this line and the dragged card is played
  dropLine() {
    return (this.fan ? this.fan.top : this.geo.zoneTop) - this.geo.lift - 6;
  }

  startDrag(p) {
    p.dragging = true;
    const b = this.buttons.get(p.card);
    const pose = this.poses.get(p.card);
    const up = this.upOf(p.card);
    p.pose = pose;
    p.up = up;
    b.classList.add('is-drag');
    if (this.lifted !== p.card) this.lift(null);
    this.setHover(null);
    const tick = () => {
      if (!this.press || this.press !== p || !p.dragging) return;
      // Lean with the horizontal speed; it settles when the finger stops
      const target = clamp(p.vx * 14, -10, 10);
      p.lean += (target - p.lean) * 0.25;
      p.vx *= 0.86;
      this.dragTo(p);
      p.raf = requestAnimationFrame(tick);
    };
    p.raf = requestAnimationFrame(tick);
    this.dragTo(p);
  }

  dragTo(p) {
    const b = this.buttons.get(p.card);
    const g = this.geo;
    const r = (p.pose.rot * Math.PI) / 180;
    // The card follows the finger from where it was picked up
    const x = p.pose.x + Math.sin(r) * p.up + (p.x - p.x0);
    const y = p.pose.y - Math.cos(r) * p.up + (p.y - p.y0);
    const rot = p.pose.rot + p.lean;
    b.style.transform = `translate(${(x - g.cw / 2).toFixed(1)}px, ${(y - g.cw * 0.7 - g.zoneTop).toFixed(1)}px) rotate(${rot.toFixed(2)}deg)`;
    b.firstElementChild.style.translate = '0 0';
    p.now = { x, y, rot, w: g.cw };
  }

  endDrag(p, play) {
    cancelAnimationFrame(p.raf);
    const b = this.buttons.get(p.card);
    if (!b) return;
    if (play && this.mode === 'play' && this.state.isLegal(p.card)) {
      this.dragPose = { card: p.card, ...p.now };
      this.finish(p.card);
      return;
    }
    // Springs back into the fan
    const from = b.style.transform;
    const rest = this.restTransform(this.poses.get(p.card));
    b.classList.remove('is-drag');
    b.firstElementChild.style.translate = '';
    b.style.transform = rest;
    if (motionMode() === 'full') {
      b.animate([{ transform: from }, { transform: rest }], { duration: 260, easing: SPRING });
    }
  }

  // After your card leaves: the others close up, and focus moves to a neighbour
  removeCard(card) {
    const b = this.buttons.get(card);
    if (!b) return;
    const hadFocus = document.activeElement === b;
    const i = this.cards.indexOf(card);
    if (this.dragPose && this.dragPose.card === card) this.dragPose = null;
    this.fresh.clear(); // the brass edges go once you play
    this.setCards(this.cards.filter((c) => c !== card));
    if (hadFocus) {
      const near = this.buttons.get(this.cards[Math.min(i, this.cards.length - 1)]);
      if (near) this.rove(near, true);
    }
  }

  markNew(cards) {
    this.fresh = new Set(cards);
    this.refresh();
  }

  setHint(cards) {
    this.hint = new Set(cards);
    this.refresh();
  }

  clearHint() {
    if (!this.hint.size) return;
    this.hint.clear();
    this.refresh();
  }

  // ---- Keys ----

  key(e) {
    const b = e.target.closest('button.hcard');
    if (!b) return;
    const list = this.cards.map((c) => this.buttons.get(c));
    const i = list.indexOf(b);
    let next = null;
    if (e.key === 'ArrowRight') next = list[Math.min(list.length - 1, i + 1)];
    else if (e.key === 'ArrowLeft') next = list[Math.max(0, i - 1)];
    else if (e.key === 'Home') next = list[0];
    else if (e.key === 'End') next = list[list.length - 1];
    else if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      this.activate(+b.dataset.card, 'key');
      return;
    } else if (e.key === 'Escape' && this.lifted !== null) {
      this.lift(null);
      e.stopPropagation();
      return;
    } else return;
    e.preventDefault();
    if (next) this.rove(next, true);
  }
}

export { EASE_OUT };
