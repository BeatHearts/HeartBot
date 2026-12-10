// Table sounds, synthesized with WebAudio: no audio files. Everything is understated (master
// gain 0.35). Browsers only allow sound after a gesture, so the AudioContext is made (or
// resumed) on the first pointerdown or key press. Muting is remembered in localStorage.

const KEY = 'beathearts:muted';
let ctx = null;
let master = null;
let noise = null; // one second of white noise, shared by every sound
let muted = read();
let quiet = 1; // the demo plays at half volume

function read() {
  try { return localStorage.getItem(KEY) === '1'; } catch { return false; }
}

export const isMuted = () => muted;

export function setMuted(on) {
  muted = !!on;
  try { localStorage.setItem(KEY, muted ? '1' : '0'); } catch { /* storage off */ }
  if (master) master.gain.setTargetAtTime(muted ? 0 : 0.35, ctx.currentTime, 0.02);
}

export function setQuiet(on) { quiet = on ? 0.5 : 1; }

function unlock() {
  try {
    if (!ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      ctx = new AC();
      master = ctx.createGain();
      master.gain.value = muted ? 0 : 0.35;
      master.connect(ctx.destination);
      noise = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate);
      const data = noise.getChannelData(0);
      for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1;
    }
    if (ctx.state === 'suspended') ctx.resume();
  } catch { ctx = null; }
}
window.addEventListener('pointerdown', unlock, { capture: true, passive: true });
window.addEventListener('keydown', unlock, { capture: true });

const ready = () => ctx && ctx.state === 'running' && !muted && !document.hidden;

// A burst of band-passed noise. f0 -> f1: the band's centre moves over the sound.
function burst({ dur, f0, f1 = f0, q = 1.2, peak, attack = 0.002, at = 0 }) {
  const t = ctx.currentTime + at;
  const src = ctx.createBufferSource();
  src.buffer = noise;
  const bp = ctx.createBiquadFilter();
  bp.type = 'bandpass';
  bp.Q.value = q;
  bp.frequency.setValueAtTime(f0, t);
  if (f1 !== f0) bp.frequency.exponentialRampToValueAtTime(f1, t + dur);
  const g = ctx.createGain();
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(peak * quiet, t + attack);
  g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  src.connect(bp).connect(g).connect(master);
  src.start(t, Math.random() * 0.5);
  src.stop(t + dur + 0.02);
}

// A sine tone that falls from f0 to f1 and dies away
function tone({ f0, f1 = f0, dur, peak, at = 0, attack = 0.004 }) {
  const t = ctx.currentTime + at;
  const o = ctx.createOscillator();
  o.type = 'sine';
  o.frequency.setValueAtTime(f0, t);
  if (f1 !== f0) o.frequency.exponentialRampToValueAtTime(f1, t + dur);
  const g = ctx.createGain();
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(peak * quiet, t + attack);
  g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  o.connect(g).connect(master);
  o.start(t);
  o.stop(t + dur + 0.02);
}

const jitter = (x, frac) => x * (1 + (Math.random() * 2 - 1) * frac);

const SOUNDS = {
  // A card put down on felt: a short soft burst, its pitch a little different each time
  place({ soft = false } = {}) {
    burst({ dur: 0.035, f0: jitter(2200, 0.08), q: 1.1, peak: soft ? 0.35 : 0.6 });
  },
  // Dealing: a quiet flick, once a round of four cards
  flick() {
    burst({ dur: 0.018, f0: jitter(2600, 0.08), q: 1.4, peak: 0.12 });
  },
  // A riffle at each new hand: about 350ms of modulated noise
  shuffle() {
    for (let i = 0; i < 9; i++) burst({ dur: 0.05, f0: jitter(1700 + i * 60, 0.1), q: 0.9, peak: 0.12 + 0.02 * Math.sin(i), at: i * 0.036 });
  },
  // The trick swept into a pile: a soft low swish with a falling band
  sweep() {
    burst({ dur: 0.18, f0: 1400, f1: 420, q: 0.8, peak: 0.22, attack: 0.03 });
  },
  // The Q♠ lands on you: a low muted thump
  thump() {
    tone({ f0: 90, f1: 60, dur: 0.16, peak: 0.7, attack: 0.005 });
  },
  // A quiet two-note chime, like a small marimba: hand over, and your first turn of a hand
  chime() {
    for (const [f, at] of [[659.3, 0], [987.8, 0.11]]) {
      tone({ f0: f, dur: 0.42, peak: 0.16, at });
      tone({ f0: f * 4, dur: 0.09, peak: 0.025, at });
    }
  },
  // A tap on a card you can't play (soft: a card lifting)
  tick({ soft = false } = {}) {
    if (soft) burst({ dur: 0.012, f0: 3200, q: 2, peak: 0.08 });
    else tone({ f0: 520, f1: 380, dur: 0.06, peak: 0.12, attack: 0.002 });
  },
};

export function sound(name, opts) {
  if (!ready()) return;
  try { SOUNDS[name]?.(opts); } catch { /* audio graph refused: stay silent */ }
}
