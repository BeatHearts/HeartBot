// Seeded random numbers, so a game can be replayed from its seed.
// makeRng(seed) returns rng(): a float in [0, 1). It uses sfc32 (small, fast, good quality),
// with its 128-bit state filled from the seed by splitmix32.

// One step of splitmix32: spreads a 32-bit number over all bits
function splitmix32(x) {
  x = (x + 0x9e3779b9) | 0;
  let z = x;
  z = Math.imul(z ^ (z >>> 16), 0x85ebca6b);
  z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35);
  return [x, (z ^ (z >>> 16)) >>> 0];
}

// A string seed becomes a 32-bit number (FNV-1a hash)
function hashString(text) {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h = Math.imul(h ^ text.charCodeAt(i), 0x01000193);
  }
  return h >>> 0;
}

// seed: any number (only its low 32 bits count) or a string
export function makeRng(seed = 0) {
  let x = typeof seed === 'string' ? hashString(seed) : Math.floor(Number(seed)) >>> 0;
  let a, b, c, d;
  [x, a] = splitmix32(x);
  [x, b] = splitmix32(x);
  [x, c] = splitmix32(x);
  [x, d] = splitmix32(x);
  const rng = () => {
    // sfc32
    const t = (((a + b) | 0) + d) | 0;
    d = (d + 1) | 0;
    a = b ^ (b >>> 9);
    b = (c + (c << 3)) | 0;
    c = (c << 21) | (c >>> 11);
    c = (c + t) | 0;
    return (t >>> 0) / 4294967296;
  };
  for (let i = 0; i < 12; i++) rng(); // warm up
  return rng;
}

// Shuffles the array in place (Fisher-Yates) and returns it
export function shuffle(array, rng) {
  for (let i = array.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = array[i];
    array[i] = array[j];
    array[j] = tmp;
  }
  return array;
}

// A fresh 32-bit seed, from the browser's (or Node's) crypto when it is there
export function randomSeed() {
  const c = globalThis.crypto;
  if (c && typeof c.getRandomValues === 'function') {
    return c.getRandomValues(new Uint32Array(1))[0];
  }
  return Math.floor(Math.random() * 4294967296) >>> 0;
}
