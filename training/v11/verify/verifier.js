/* Proposal verifier E. No filtering, geometry edits or network requests. */
(() => {
  'use strict';
  const P = 48, D = 2 * P, AREA = P * P, BATCH = 32;

  // Half-pixel bilinear resampling with integer weights, as in train_verifier.py.
  function axis(left, right, side, limit) {
    const index = new Int32Array(P), weight = new Int32Array(P);
    for (let i = 0; i < P; i++) {
      const num = Math.min((limit - 1) * D, Math.max(0,
          (left + right - 1) * P + (2 * i + 1 - P) * side));
      index[i] = Math.floor(num / D);
      weight[i] = num - index[i] * D;
    }
    return [index, weight];
  }

  function patch(data, w, h, box, dst, start) {
    const [x0, y0, x1, y1] = box.map(Math.round);
    if (![x0, y0, x1, y1].every(Number.isFinite) || x1 <= x0 || y1 <= y0)
      throw new Error('Invalid verifier proposal');
    const side = 2 * Math.max(8, x1 - x0, y1 - y0);
    const [xs, wx] = axis(x0, x1, side, w);
    const [ys, wy] = axis(y0, y1, side, h);
    for (let y = 0; y < P; y++) {
      const top = ys[y] * w, bottom = Math.min(ys[y] + 1, h - 1) * w;
      const fy = wy[y];
      for (let x = 0; x < P; x++) {
        const left = xs[x], right = Math.min(left + 1, w - 1), fx = wx[x];
        const a = 4 * (top + left), b = 4 * (top + right);
        const c = 4 * (bottom + left), d = 4 * (bottom + right);
        for (let ch = 0; ch < 3; ch++) {
          const v0 = (D - fx) * data[a + ch] + fx * data[b + ch];
          const v1 = (D - fx) * data[c + ch] + fx * data[d + ch];
          dst[start + ch * AREA + y * P + x] =
              Math.round(((D - fy) * v0 + fy * v1) / (D * D)) / 255;
        }
      }
    }
  }

  async function score(session, pic, proposals) {
    if (!proposals.length) return proposals;
    const w = pic.width, h = pic.height;
    const data = pic.getContext('2d').getImageData(0, 0, w, h).data;
    for (let offset = 0; offset < proposals.length; offset += BATCH) {
      const n = Math.min(BATCH, proposals.length - offset);
      const rgb = new Float32Array(n * 3 * AREA);
      for (let j = 0; j < n; j++)
        patch(data, w, h, proposals[offset + j].box, rgb, j * 3 * AREA);
      const tensor = new ort.Tensor('float32', rgb, [n, 3, P, P]);
      const outputs = await session.run({[session.inputNames[0]]: tensor});
      const logits = outputs[session.outputNames[0]].data;
      if (logits.length !== n * 3) throw new Error('Verifier output shape mismatch');
      for (let j = 0; j < n; j++) {
        const a = logits[j * 3], b = logits[j * 3 + 1], c = logits[j * 3 + 2];
        const m = Math.max(a, b, c), v = Math.exp(c - m);
        const p = v / (Math.exp(a - m) + Math.exp(b - m) + v);
        if (!Number.isFinite(p)) throw new Error('Non-finite verifier output');
        proposals[offset + j].verify = p;
      }
    }
    return proposals;
  }
  globalThis.Verifier = {score};
})();
