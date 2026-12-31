/* Field Scout Pro | dense Scout inference in a classic worker or Node.js.
   The caller supplies both binary buffers. This module has no network code. */
(function (scope) {
  'use strict';
  const maxSide = 608;
  const trunk = 387568;

  function loadWeights(bytes, dst) {
    const src = ArrayBuffer.isView(bytes)
      ? new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
      : new DataView(bytes);
    // For subnormal values the exponent is fixed and there is no implicit 1.
    const scales = Array.from({length:31}, (_,i) => 2 ** (Math.max(1,i) - 25));
    for (let i=0; i<dst.length; i++) {
      const bits = src.getUint16(2*i, true);
      const exp = (bits >> 10) & 31;
      if (exp === 31) throw Error('Non-finite model coefficient.');
      dst[i] = (bits & 32768 ? -1 : 1) * ((bits & 1023) + (exp ? 1024 : 0)) * scales[exp];
    }
  }

  // Mirror the photo at both edges, repeating the edge pixel, even for width 1.
  function mirror(index, length) {
    const period = 2 * length;
    const i = ((index % period) + period) % period;
    return i < length ? i : period - 1 - i;
  }

  async function create(wasmBytes, weightsBytes, K) {
    if (!Number.isInteger(K) || K < 1 || K > 16) throw Error('Expected 1 to 16 output channels.');
    const count = trunk + 9 * K;
    if (weightsBytes?.byteLength !== 2 * count) throw Error('Wrong model size for this channel count.');
    const {instance} = await WebAssembly.instantiate(wasmBytes, {});
    const core = instance.exports;
    if (typeof core.scores !== 'function' || core.run?.length !== 2) throw Error('Expected the dense Scout engine.');
    const memory = core.memory.buffer;
    loadWeights(weightsBytes, new Float32Array(memory, core.weights(), count));

    function run(rgba, width, height) {
      if (!Number.isInteger(width) || !Number.isInteger(height) ||
          width < 1 || height < 1 || width > maxSide || height > maxSide) {
        throw Error('Expected width and height between 1 and 608 pixels.');
      }
      if (!(rgba instanceof Uint8ClampedArray || rgba instanceof Uint8Array) ||
          (rgba.length !== 4 * width * height && rgba.length !== 3 * width * height)) {
        throw Error('Expected RGB or RGBA bytes matching the image size.');
      }
      const channels = rgba.length / (width * height);
      const n = Math.ceil(Math.max(width,height) / 32) * 32;
      const left = Math.floor((n - width) / 2), top = Math.floor((n - height) / 2);
      const input = new Uint8Array(memory, core.pixels(), n*n*4);
      if (channels === 4 && width === n && height === n) input.set(rgba);
      else {
        for (let y=0; y<n; y++) {
          const row = mirror(y - top, height) * width;
          for (let x=0; x<n; x++) {
            const from = channels * (row + mirror(x - left, width)), to = 4 * (y*n+x);
            input[to] = rgba[from];
            input[to+1] = rgba[from+1];
            input[to+2] = rgba[from+2];
            // The fourth byte is ignored by the RGB network.
          }
        }
      }
      if (core.run(n, K) !== count) throw Error('Incompatible model and engine.');
      const scratch = new Float32Array(memory, core.scores(), K*n*n);
      // Copies remain valid after another pass and can be transferred to a UI thread.
      return Array.from({length:K}, (_,c) => {
        const base = c*n*n + top*n + left;
        if (width === n) return scratch.slice(base, base + width*height);
        const plane = new Float32Array(width * height);
        for (let y=0; y<height; y++) {
          const offset = base + y*n;
          plane.set(scratch.subarray(offset, offset + width), y*width);
        }
        return plane;
      });
    }
    return {run};
  }
  if (typeof module !== 'undefined' && module.exports) module.exports = {create};
  else scope.SevenNet = {create};
})(globalThis);
