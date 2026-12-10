// The cream paper sheets laid on the table: the start sheet, the menu and settings, the
// scorepad and the confirm card. While a modal sheet is open the rest of the page is inert,
// so focus stays inside; it returns to the opener on close.

import { avatarHTML, ICONS, nameParts } from '../ui/art.js';
import { plural, PASS_WORDS } from './narrate.js';
import { esc } from '../pages/data.js';

// A name for a narrow column: "Soloist" over "(System A)"
function nameHTML(name) {
  const [main, tag] = nameParts(name);
  return esc(main) + (tag ? `<span class="name-tag">${esc(tag)}</span>` : '');
}

let uid = 0;
const open = []; // modal sheets on screen, newest last
const pageParts = () => [...document.querySelectorAll('.bar, .table, .start')];

export const sheetOpen = () => open.length > 0;
export const topSheet = () => open[open.length - 1] || null;
let onChange = () => {};
export function onSheetsChange(fn) { onChange = fn; }

// Opens a modal sheet. kind: 'sheet' (from the bottom on phones, centred on wider screens),
// 'pad' (the scorepad: over the lower half, no scrim) or 'card' (a small centred card).
// dismiss: the value given when Escape or the scrim closes it (undefined: they don't).
export function openModal({ html, kind = 'sheet', name = '', labelId, dismiss, focus }) {
  const opener = document.activeElement;
  const root = document.createElement('div');
  root.className = `sheet-root is-${kind}${name ? ` sheet-${name}` : ''}`;
  root.innerHTML = `${kind === 'pad' ? '' : '<div class="scrim"></div>'}<div class="paper on-paper" role="dialog" aria-modal="true" aria-labelledby="${labelId}" tabindex="-1">${html}</div>`;
  document.body.append(root);
  const box = root.querySelector('.paper');
  for (const el of pageParts()) el.inert = true;
  let done;
  const result = new Promise((resolve) => { done = resolve; });
  const entry = { name, box, root };
  open.push(entry);
  onChange();

  const close = (value) => {
    if (!root.isConnected || root.classList.contains('is-leaving')) return;
    const i = open.indexOf(entry);
    if (i >= 0) open.splice(i, 1);
    root.classList.add('is-leaving');
    setTimeout(() => root.remove(), 220);
    if (!open.length) for (const el of pageParts()) el.inert = false;
    if (opener && opener.isConnected && typeof opener.focus === 'function') opener.focus({ preventScroll: true });
    onChange();
    done(value);
  };
  entry.close = close;

  root.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && dismiss !== undefined) {
      e.stopPropagation();
      close(dismiss);
    } else if (e.key === 'Tab') {
      const items = [...box.querySelectorAll('button, [href], [tabindex]:not([tabindex="-1"])')].filter((x) => !x.disabled && x.offsetParent !== null);
      if (!items.length) return;
      const first = items[0];
      const last = items[items.length - 1];
      const at = document.activeElement;
      if (at === box || !box.contains(at)) { e.preventDefault(); (e.shiftKey ? last : first).focus(); }
      else if (e.shiftKey && at === first) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && at === last) { e.preventDefault(); first.focus(); }
    }
  });
  root.querySelector('.scrim')?.addEventListener('click', () => { if (dismiss !== undefined) close(dismiss); });
  box.addEventListener('click', (e) => {
    const b = e.target.closest('[data-value]');
    if (b && box.contains(b) && b.dataset.choice !== undefined) close(b.dataset.value);
  });
  requestAnimationFrame(() => {
    const target = (focus && box.querySelector(focus)) || box.querySelector('[data-autofocus]') || box;
    target.focus({ preventScroll: true });
  });
  return { box, close, result, root };
}

// A short question with buttons: [{label, value, primary, focus}]
export function choose({ title, body = '', buttons, dismiss }) {
  const id = `sh-${++uid}`;
  const html = `<h2 class="card-title" id="${id}">${esc(title)}</h2>${body ? `<p class="card-text">${esc(body)}</p>` : ''}` +
    `<div class="card-actions">${buttons.map((b) => `<button type="button" class="${b.primary ? 'btn-primary' : 'btn-text'}" data-choice data-value="${esc(b.value)}"${b.focus ? ' data-autofocus' : ''}>${esc(b.label)}</button>`).join('')}</div>`;
  return openModal({ html, kind: 'card', name: 'confirm', labelId: id, dismiss }).result;
}

// ---- Switches and the segmented control ----

function switchHTML(id, on, label) {
  return `<button type="button" class="switch" role="switch" id="${id}" aria-checked="${!!on}"${label ? ` aria-label="${esc(label)}"` : ''}><i></i></button>`;
}

function wireSwitch(sw, onFlip) {
  sw.addEventListener('click', () => {
    const on = sw.getAttribute('aria-checked') !== 'true';
    sw.setAttribute('aria-checked', String(on));
    onFlip(on);
  });
}

function segmented(name, options, value, labelId) {
  return `<div class="seg" role="radiogroup" aria-labelledby="${labelId}" data-setting="${name}">` +
    options.map(([v, text]) => `<button type="button" role="radio" data-v="${v}" aria-checked="${v === value}" tabindex="${v === value ? 0 : -1}">${text}</button>`).join('') +
    '</div>';
}

function wireSegmented(group, onPick) {
  const items = [...group.querySelectorAll('[role="radio"]')];
  const pick = (b, focus) => {
    for (const x of items) {
      x.setAttribute('aria-checked', String(x === b));
      x.tabIndex = x === b ? 0 : -1;
    }
    if (focus) b.focus();
    onPick(b.dataset.v);
  };
  group.addEventListener('click', (e) => {
    const b = e.target.closest('[role="radio"]');
    if (b) pick(b, false);
  });
  group.addEventListener('keydown', (e) => {
    const i = items.indexOf(document.activeElement);
    if (i < 0) return;
    let j = -1;
    if (e.key === 'ArrowRight' || e.key === 'ArrowDown') j = (i + 1) % items.length;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') j = (i - 1 + items.length) % items.length;
    if (j >= 0) {
      e.preventDefault();
      pick(items[j], true);
    }
  });
}

// ---- The menu, and the settings inside it ----

const SPEED_OPTIONS = [['relaxed', 'Relaxed'], ['normal', 'Normal'], ['fast', 'Fast']];

// Your record in one line: "5 wins in 12 games · 6.8 points a hand", or before your first
// finished game "6.8 points a hand over 7 hands"
function recordText(r) {
  const avg = `${(r.points / r.hands).toFixed(1)} points a hand`;
  return r.games ? `${plural(r.wins, 'win')} in ${plural(r.games, 'game')} · ${avg}` : `${avg} over ${plural(r.hands, 'hand')}`;
}

// o: {seated, hasLast, settings, vibrates, record, onAction(name), onSetting(key, value)}
// record: your {games, wins, hands, points}, or null before your first finished hand
export function openMenu(o) {
  const id = `sh-${++uid}`;
  const dlg = openModal({ html: '', kind: 'sheet', name: 'menu', labelId: id, dismiss: null });
  const { box } = dlg;
  const showMenu = () => {
    const s = o.settings;
    box.innerHTML = `<div class="sheet-head"><h2 id="${id}">Menu</h2><button type="button" class="icon-btn" data-close aria-label="Close">${ICONS.close}</button></div>` +
      '<div class="rows">' +
      (o.seated ? '<button type="button" class="row" data-action="new">New game</button>' +
        '<button type="button" class="row" data-action="change">Change opponents</button>' +
        `<button type="button" class="row" data-action="last"${o.hasLast ? '' : ' disabled'}>Last trick<span class="row-note">${o.hasLast ? 'L' : 'after the first trick'}</span></button>` +
        '<button type="button" class="row" data-action="scores">Score sheet</button>' : '') +
      `<div class="row is-switch"><label for="sw-hints">Show hints<span class="row-note">The card our bot would play</span></label>${switchHTML('sw-hints', s.hints)}</div>` +
      `<button type="button" class="row" data-action="settings">Settings<span class="row-go">${ICONS.next}</span></button>` +
      (o.record ? `<div class="row is-info">Your record<span class="row-note">${recordText(o.record)}</span></div>` : '') +
      '</div>' +
      '<nav class="sheet-links" aria-label="Pages"><a href="rules.html">Rules</a><a href="bots.html">Bots</a><a href="about.html">About</a></nav>';
    wireSwitch(box.querySelector('#sw-hints'), (on) => o.onSetting('hints', on));
    box.querySelector('[data-close]').addEventListener('click', () => dlg.close(null));
    box.querySelectorAll('[data-action]').forEach((b) => b.addEventListener('click', () => {
      const a = b.dataset.action;
      if (a === 'settings') {
        showSettings();
        return;
      }
      dlg.close(null);
      o.onAction(a);
    }));
  };
  const showSettings = () => {
    const s = o.settings;
    const sid = `sh-${++uid}`;
    box.setAttribute('aria-labelledby', sid);
    box.innerHTML = `<div class="sheet-head"><button type="button" class="icon-btn" data-back aria-label="Back to the menu">${ICONS.back}</button><h2 id="${sid}">Settings</h2><button type="button" class="icon-btn" data-close aria-label="Close">${ICONS.close}</button></div>` +
      '<div class="rows">' +
      `<div class="row is-field"><span id="lab-speed">Bot speed</span>${segmented('speed', SPEED_OPTIONS, s.speed === 'instant' ? 'fast' : s.speed, 'lab-speed')}</div>` +
      `<div class="row is-switch"><label for="sw-four">Four-color deck<span class="row-note"><span class="c-blue">♦</span> blue, <span class="c-green">♣</span> green</span></label>${switchHTML('sw-four', s.fourColor)}</div>` +
      `<div class="row is-switch"><label for="sw-vib">Vibration<span class="row-note">${o.vibrates ? 'A light buzz when you play' : 'Not available on this device'}</span></label>${switchHTML('sw-vib', s.vibration)}</div>` +
      '</div>' +
      '<p class="sheet-foot if-hover">Keys: ← → choose a card, Enter plays it, H shows a hint, L the last trick.</p>';
    wireSegmented(box.querySelector('.seg'), (v) => o.onSetting('speed', v));
    wireSwitch(box.querySelector('#sw-four'), (on) => o.onSetting('fourColor', on));
    wireSwitch(box.querySelector('#sw-vib'), (on) => o.onSetting('vibration', on));
    box.querySelector('[data-close]').addEventListener('click', () => dlg.close(null));
    box.querySelector('[data-back]').addEventListener('click', () => {
      box.setAttribute('aria-labelledby', id);
      showMenu();
      box.querySelector('[data-action="settings"]')?.focus();
    });
    box.querySelector('[data-back]').focus();
  };
  if (o.view === 'settings') showSettings();
  else showMenu();
  requestAnimationFrame(() => box.querySelector('[data-close]')?.focus({ preventScroll: true }));
  return dlg;
}

// ---- The scorepad ----

// info: {title, handNo, history: [[4 penalties] per hand], totals, names, avatars, target,
//   nextDir, gameOver, winners}. mode 'hand': at the end of a hand (Next hand, or Play again
//   and Change opponents at game over); 'view': from the menu (Close).
export function openScorepad(info, mode = 'hand') {
  const id = `sh-${++uid}`;
  const low = Math.min(...info.totals);
  const cols = [0, 1, 2, 3];
  const winners = new Set(info.gameOver ? info.winners : []);
  const head = cols.map((s) => `<th scope="col">${info.avatars[s] || ''}<span class="pad-name">${nameHTML(info.names[s])}</span></th>`).join('');
  const rows = info.history.map((pen, i) => {
    const now = mode === 'hand' && i === info.history.length - 1;
    return `<tr class="${now ? 'is-now' : ''}"><th scope="row" class="h-no">${i + 1}</th>${cols.map((s) => `<td class="num">${pen[s]}</td>`).join('')}</tr>`;
  }).join('');
  const totals = cols.map((s) => {
    const cls = [info.totals[s] === low ? 'is-low' : '', winners.has(s) ? 'is-winner' : ''].filter(Boolean).join(' ');
    return `<td class="num${cls ? ` ${cls}` : ''}"><span>${info.totals[s]}</span></td>`;
  }).join('');
  const passNext = info.nextDir ? `pass ${PASS_WORDS[info.nextDir]}` : 'no passing';
  let sub;
  if (mode === 'view') sub = info.history.length ? `After ${plural(info.history.length, 'hand')}. Lowest total wins when someone reaches ${info.target}.` : `No hands finished yet. Lowest total wins when someone reaches ${info.target}.`;
  else if (info.gameOver) sub = `Final scores after ${plural(info.history.length, 'hand')}. Lowest total wins.`;
  else sub = `Hand ${info.handNo}. Lowest total wins when someone reaches ${info.target}.`;
  let actions;
  if (mode === 'view') actions = '<button type="button" class="btn-primary" data-choice data-value="close" data-autofocus>Close</button>';
  else if (info.gameOver) actions = '<button type="button" class="btn-text" data-choice data-value="change">Change opponents</button><button type="button" class="btn-primary" data-choice data-value="again" data-autofocus>Play again</button>';
  else actions = `<button type="button" class="btn-primary" data-choice data-value="next" data-autofocus>Next hand<span class="btn-note"> · ${passNext}</span></button>`;
  const html = `<div class="pad-head"><h2 id="${id}">${esc(info.title)}</h2><p>${esc(sub)}</p></div>` +
    `<div class="pad-scroll"><table class="pad"><thead><tr><th scope="col" class="h-no"><span class="sr-only">Hand</span></th>${head}</tr></thead>` +
    `<tbody>${rows}</tbody><tfoot><tr><th scope="row" class="h-no">Total</th>${totals}</tr></tfoot></table></div>` +
    `<div class="pad-actions">${actions}</div>`;
  const dlg = openModal({ html, kind: 'pad', name: 'pad', labelId: id, dismiss: mode === 'view' ? 'close' : undefined });
  const scroller = dlg.box.querySelector('.pad-scroll');
  scroller.scrollTop = scroller.scrollHeight;
  return dlg.result;
}

// ---- The start sheet (not modal: the demo plays above it) ----

export class StartSheet {
  // el: the .start element. h: {onDeal, onResume, onPick(seat, id), onList(open)}
  constructor(el, h) {
    this.el = el;
    this.h = h;
    this.data = null;
    this.listSeat = 0;
    el.addEventListener('click', (e) => {
      const t = e.target.closest('button');
      if (!t || !el.contains(t)) return;
      if (t.matches('[data-deal]')) h.onDeal();
      else if (t.matches('[data-resume]')) h.onResume();
      else if (t.matches('.pick')) this.showList(+t.dataset.seat);
      else if (t.matches('[data-back]')) this.closeList(true);
      else if (t.matches('.opt')) {
        const seat = this.listSeat;
        this.closeList(false);
        h.onPick(seat, t.dataset.id);
        requestAnimationFrame(() => this.el.querySelector(`.pick[data-seat="${seat}"]`)?.focus({ preventScroll: true }));
      }
    });
    el.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && this.listSeat) {
        e.stopPropagation();
        this.closeList(true);
      }
    });
  }

  // data: {seats: [{id, name, mark, tint}] x3, bots: [{id, name, note: {text, more}, mark, tint}],
  //   saved: {hand, points} | null, error: text | '', fair: text}
  render(data) {
    this.data = data;
    if (this.listSeat) {
      this.renderList();
      return;
    }
    const where = ['', 'Left', 'Across', 'Right'];
    this.el.innerHTML = '<h2 class="start-title" id="start-title">Play Hearts against our bots</h2>' +
      '<div class="picks" role="group" aria-label="Your opponents">' +
      data.seats.map((b, i) => `<button type="button" class="pick" data-seat="${i + 1}" aria-label="${where[i + 1]} seat: ${esc(b.name)}. Change">` +
        `${avatarHTML(b.mark, b.tint)}<span class="pick-where">${where[i + 1]}</span><span class="pick-name">${nameHTML(b.name)}</span></button>`).join('') +
      '</div>' +
      `<p class="fair">${esc(data.fair)}</p>` +
      (data.error ? `<p class="start-error" role="alert">${data.error}</p>` : '') +
      '<div class="start-actions">' +
      (data.saved ? `<button type="button" class="btn-text btn-resume" data-resume><span class="u">Resume game</span><span class="btn-note">hand ${data.saved.hand}, ${plural(data.saved.points, 'point')}</span></button>` : '') +
      '<button type="button" class="btn-primary" data-deal>Deal me in</button></div>';
    this.el.setAttribute('aria-labelledby', 'start-title');
  }

  showList(seat) {
    this.listSeat = seat;
    this.renderList();
    this.h.onList?.(true);
    requestAnimationFrame(() => (this.el.querySelector('.opt[aria-pressed="true"]') || this.el.querySelector('.opt'))?.focus({ preventScroll: true }));
  }

  renderList() {
    const seat = this.listSeat;
    const where = ['', 'Left', 'Across', 'Right'][seat];
    const current = this.data.seats[seat - 1].id;
    this.el.innerHTML = `<div class="list-head"><button type="button" class="icon-btn" data-back aria-label="Back">${ICONS.back}</button><h2 class="start-title" id="list-title">${where} seat</h2></div>` +
      '<div class="opts" role="group" aria-labelledby="list-title">' +
      this.data.bots.map((b) => `<button type="button" class="opt" data-id="${esc(b.id)}" aria-pressed="${b.id === current}">` +
        `${avatarHTML(b.mark, b.tint)}<span class="opt-text"><span class="opt-name">${esc(b.name)}</span><span class="opt-note">${esc(b.note.text)}</span>` +
        (b.note.more ? `<span class="opt-more">${esc(b.note.more)}</span>` : '') + '</span>' +
        `<span class="opt-check" aria-hidden="true">${b.id === current ? ICONS.check : ''}</span></button>`).join('') +
      '</div>';
    this.el.setAttribute('aria-labelledby', 'list-title');
  }

  closeList(refocus) {
    if (!this.listSeat) return;
    const seat = this.listSeat;
    this.listSeat = 0;
    this.render(this.data);
    this.h.onList?.(false);
    if (refocus) this.el.querySelector(`.pick[data-seat="${seat}"]`)?.focus({ preventScroll: true });
  }
}
