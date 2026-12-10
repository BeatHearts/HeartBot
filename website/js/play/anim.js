// Card flights with the Web Animations API. Only transform and opacity ever animate.
//
// A flight is a card on a layer above the table that moves from one pose to another and can
// turn over on the way. A pose is {x, y, rot, w}: the card's centre in window coordinates,
// its rotation in degrees and its width. Every flight returns a promise, so the game waits for
// animations instead of guessing timers.
//
// Motion: 'full', 'reduced' (prefers-reduced-motion: a 120ms fade where the card lands) or
// 'off' (the debug speed "instant": nothing animates).

export const EASE_OUT = 'cubic-bezier(.2,.8,.2,1)';
export const EASE_IN = 'cubic-bezier(.5,0,.75,0)';
export const SPRING = 'cubic-bezier(.34,1.56,.64,1)';

let layer = null;
let motion = 'full';
const live = new Set(); // flyers on screen

export function initFlights(el) { layer = el; }
export function setMotion(m) { motion = m; }
export const motionMode = () => motion;

// The transform that puts a card of width w (height 1.4w) at a pose
export function poseTransform(p, w, scale = 1) {
  const h = w * 1.4;
  return `translate(${(p.x - w / 2).toFixed(1)}px, ${(p.y - h / 2).toFixed(1)}px) rotate(${(p.rot || 0).toFixed(2)}deg) scale(${scale.toFixed(4)})`;
}

// fly({from, to, face, flip, duration, delay, easing, endScale, fadeOut, flipAt, onStart})
//   face      html of the card face; without it the card is a back
//   flip      'toFace': starts as a back and turns over; 'toBack': the other way
//   endScale  scale at the end, relative to `to.w`
//   fadeOut   fade out over the last part of the flight (the trick going into its pile)
// Resolves to the flyer element (call drop(el) once the real card is shown), or null.
export function fly(o) {
  if (motion === 'off' || !layer) return Promise.resolve(null);
  const { from, to, face = '', flip = null, duration = 280, delay = 0, easing = EASE_OUT,
    endScale = 1, fadeOut = false, flipAt = 0.5, glow = '' } = o;
  const w = to.w;
  const el = document.createElement('div');
  el.className = `flyer${glow ? ` ${glow}` : ''}`;
  el.style.setProperty('--w', `${w}px`);
  const backHTML = '<div class="card back"></div>';
  const faceHTML = face ? `<div class="card">${face}</div>` : backHTML;
  if (flip) {
    const first = flip === 'toFace' ? backHTML : faceHTML;
    const last = flip === 'toFace' ? faceHTML : backHTML;
    el.innerHTML = `<div class="flip">${first}${last}</div>`;
  } else {
    el.innerHTML = `<div class="flip">${faceHTML}</div>`;
  }
  layer.append(el);
  live.add(el);

  if (motion === 'reduced') {
    // No travel: the card fades in where it lands, or fades out where it was
    const at = fadeOut ? from : to;
    el.style.transform = poseTransform(at, w, fadeOut ? from.w / w : endScale);
    if (flip) el.firstChild.firstChild.style.opacity = flip === 'toFace' ? '0' : '1';
    if (flip && fadeOut) el.firstChild.lastChild.style.opacity = '0';
    const frames = fadeOut ? [{ opacity: 1 }, { opacity: 0 }] : [{ opacity: 0 }, { opacity: 1 }];
    return el.animate(frames, { duration: 120, delay: Math.min(delay, 120), fill: 'both' }).finished.then(() => el, () => el);
  }

  const timing = { duration, delay, fill: 'both' };
  const frames = [
    { transform: poseTransform(from, w, from.w / w) },
    { transform: poseTransform(to, w, endScale) },
  ];
  const move = el.animate(frames, { ...timing, easing });
  if (flip) {
    const inner = el.firstChild;
    const [a, b] = inner.children;
    const lo = Math.max(0, flipAt - 0.08);
    const hi = Math.min(1, flipAt + 0.08);
    inner.animate([{ transform: 'scaleX(1)' }, { transform: 'scaleX(.02)', offset: lo }, { transform: 'scaleX(.02)', offset: hi }, { transform: 'scaleX(1)' }], { ...timing, easing: 'linear' });
    a.animate([{ opacity: 1 }, { opacity: 1, offset: flipAt }, { opacity: 0, offset: flipAt }, { opacity: 0 }], timing);
    b.animate([{ opacity: 0 }, { opacity: 0, offset: flipAt }, { opacity: 1, offset: flipAt }, { opacity: 1 }], timing);
  }
  if (fadeOut) el.animate([{ opacity: 1 }, { opacity: 1, offset: 0.7 }, { opacity: 0 }], { ...timing, easing: 'linear' });
  return move.finished.then(() => el, () => el);
}

// Removes a flyer (after the real card is shown in its place)
export function drop(el) {
  if (!el) return;
  live.delete(el);
  el.remove();
}

// Stops every flight at once (a game was stopped, or a tap skipped the deal)
export function cancelFlights() {
  for (const el of live) {
    for (const a of el.getAnimations({ subtree: true })) a.cancel();
    el.remove();
  }
  live.clear();
}

// Puts every flight to the end at once (a tap skips the deal); their promises resolve
export function finishFlights() {
  for (const el of live) {
    for (const a of el.getAnimations({ subtree: true })) {
      try { a.finish(); } catch { a.cancel(); }
    }
  }
}

// A hidden tab pauses every animation; it goes on when the tab is shown again
export function pauseFlights(on) {
  for (const el of document.querySelectorAll('.flyer, .tcard, .hcard, .hcard > .card')) {
    for (const a of el.getAnimations()) {
      if (on && a.playState === 'running') a.pause();
      else if (!on && a.playState === 'paused') a.play();
    }
  }
}

// A short animation on an element that stays where it is. Resolves when it ends.
export function play(el, frames, options) {
  if (motion !== 'full' || !el) return Promise.resolve();
  return el.animate(frames, options).finished.catch(() => {});
}
