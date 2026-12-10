// A tiny neural network runtime for the trained bots, in plain JavaScript (browser and node).
//
// Each of our networks is the policy part of a Stable-Baselines3 MlpPolicy:
//   input -> Linear 256 -> tanh -> Linear 256 -> tanh -> Linear out
// scripts/export_web.py saves one network as one little-endian binary file:
// W1 (inputs x outputs, row by row), b1, W2, b2, W3, b3, all float16 or all float32.
//
//   const net = decodeNet(arrayBuffer, [1040, 256, 256, 52], 'float16');
//   const logits = net.forward(x); // a new Float64Array of 52 numbers

const BYTES_PER_NUMBER = { float16: 2, float32: 4 };

// ---- Half floats (float16) ----

// One float16 bit pattern (0..65535) as a number. Layout: 1 sign bit, 5 exponent bits, 10 fraction bits.
export function halfToFloat(bits) {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0) return sign * fraction * 2 ** -24; // zero or subnormal: (fraction / 1024) * 2^-14
  if (exponent === 31) return fraction === 0 ? sign * Infinity : NaN; // infinity, or not a number
  return sign * (1024 + fraction) * 2 ** (exponent - 25); // normal: (1 + fraction / 1024) * 2^(exponent - 15)
}

// All 65,536 float16 values, made once on first use: decoding is then one lookup per number
let halfTable = null;
function getHalfTable() {
  if (!halfTable) {
    halfTable = new Float32Array(65536);
    for (let bits = 0; bits < 65536; bits++) halfTable[bits] = halfToFloat(bits);
  }
  return halfTable;
}

// ---- Reading a weights file ----

// `count` numbers starting at byte `offset`, as a Float32Array
function readNumbers(view, offset, count, dtype) {
  const out = new Float32Array(count);
  if (dtype === 'float32') {
    for (let k = 0; k < count; k++) out[k] = view.getFloat32(offset + 4 * k, true);
  } else {
    const table = getHalfTable();
    for (let k = 0; k < count; k++) out[k] = table[view.getUint16(offset + 2 * k, true)];
  }
  return out;
}

// How many numbers a network with these layer sizes has (weights and biases)
export function numberCount(sizes) {
  let total = 0;
  for (let k = 0; k + 1 < sizes.length; k++) total += sizes[k] * sizes[k + 1] + sizes[k + 1];
  return total;
}

// Download size in bytes of a trained bot's weight files (a manifest entry: its nets and dtype)
export function weightBytes(entry) {
  const width = BYTES_PER_NUMBER[entry.dtype || 'float16'];
  let total = 0;
  for (const net of Object.values(entry.nets)) total += numberCount(net.layers) * width;
  return total;
}

// Builds a Net from a weights file. data: an ArrayBuffer, or a view of one (such as a node Buffer).
// sizes: [inputs, 256, 256, outputs], as in the manifest. dtype: 'float16' or 'float32'.
export function decodeNet(data, sizes, dtype = 'float16') {
  const width = BYTES_PER_NUMBER[dtype];
  if (!width) throw new Error(`unknown dtype ${dtype}: use float16 or float32`);
  if (!Array.isArray(sizes) || sizes.length < 2 || !sizes.every((n) => Number.isInteger(n) && n > 0)) {
    throw new Error(`bad layer sizes ${JSON.stringify(sizes)}`);
  }
  const view = ArrayBuffer.isView(data)
    ? new DataView(data.buffer, data.byteOffset, data.byteLength) // only the viewed bytes
    : new DataView(data); // an ArrayBuffer
  const expected = numberCount(sizes) * width;
  if (view.byteLength !== expected) {
    throw new Error(`the weights file has ${view.byteLength} bytes, but layers ${sizes.join('-')} `
      + `in ${dtype} need ${expected}`);
  }
  const layers = [];
  let offset = 0;
  for (let k = 0; k + 1 < sizes.length; k++) {
    const inputs = sizes[k];
    const outputs = sizes[k + 1];
    const w = readNumbers(view, offset, inputs * outputs, dtype);
    offset += inputs * outputs * width;
    const b = readNumbers(view, offset, outputs, dtype);
    offset += outputs * width;
    layers.push({ inputs, outputs, w, b });
  }
  return new Net(layers);
}

// ---- The network ----

export class Net {
  // layers: [{inputs, outputs, w: Float32Array(inputs * outputs) row by row, b: Float32Array(outputs)}]
  constructor(layers) {
    if (!layers.length) throw new Error('a network needs at least one layer');
    layers.forEach((layer, k) => {
      if (layer.w.length !== layer.inputs * layer.outputs || layer.b.length !== layer.outputs) {
        throw new Error(`layer ${k}: weights do not match its size`);
      }
      if (k > 0 && layer.inputs !== layers[k - 1].outputs) throw new Error(`layer ${k}: wrong number of inputs`);
    });
    this.layers = layers;
    this.inputSize = layers[0].inputs;
    this.outputSize = layers[layers.length - 1].outputs;
    this.sizes = [this.inputSize, ...layers.map((layer) => layer.outputs)];
    this._hidden = layers.map((layer) => new Float64Array(layer.outputs)); // reused between calls
  }

  // The network's outputs (logits) for one input of inputSize numbers, as a new Float64Array.
  // A tanh follows every layer but the last, like SB3's MlpPolicy. Sums are in float64.
  // Zero inputs are skipped: our encodings are mostly zeros, so the first layer gets much faster.
  forward(x) {
    if (x.length !== this.inputSize) throw new Error(`the network needs ${this.inputSize} inputs, not ${x.length}`);
    const last = this.layers.length - 1;
    let input = x;
    for (let k = 0; k <= last; k++) {
      const { inputs, outputs, w, b } = this.layers[k];
      const out = k === last ? new Float64Array(outputs) : this._hidden[k];
      for (let j = 0; j < outputs; j++) out[j] = b[j];
      for (let i = 0; i < inputs; i++) {
        const v = input[i];
        if (v === 0) continue;
        const row = i * outputs; // the weights from input i to every output
        for (let j = 0; j < outputs; j++) out[j] += v * w[row + j];
      }
      if (k < last) for (let j = 0; j < outputs; j++) out[j] = Math.tanh(out[j]);
      input = out;
    }
    return input;
  }
}

// ---- Loading ----

// The default loader: downloads a file (relative URLs are relative to the page) as an ArrayBuffer.
// 'no-cache' asks the server whether the file changed, so new weights show up at once.
export async function fetchBytes(url) {
  const response = await fetch(url, { cache: 'no-cache' });
  if (!response.ok) throw new Error(`could not load ${url}: ${response.status} ${response.statusText}`);
  return response.arrayBuffer();
}
