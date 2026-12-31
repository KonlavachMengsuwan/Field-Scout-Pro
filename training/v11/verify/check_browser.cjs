/* Offline smoke test of Python vs. browser patches and ONNX probability. */
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const {chromium} = require('playwright');

async function check() {
  const modelPath = process.argv[2];
  const dist = path.resolve(__dirname, '../kit/work/pro/web/package/dist');
  const fixture = JSON.parse(fs.readFileSync(modelPath.replace(/\.onnx$/, '.json'), 'utf8'));
  const browser = await chromium.launch({channel: 'chrome', headless: true, args: ['--disable-gpu']});
  try {
    const page = await browser.newPage({offline: true});
    await page.addScriptTag({path: path.join(dist, 'ort.wasm.min.js')});
    await page.addScriptTag({path: path.join(__dirname, 'verifier.js')});
    const out = await page.evaluate(async ({model, wasm, boxes}) => {
      function bytes(s) { return Uint8Array.from(atob(s), c => c.charCodeAt(0)); }
      const url = URL.createObjectURL(new Blob([bytes(wasm)], {type: 'application/wasm'}));
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      ort.env.wasm.simd = true;
      ort.env.wasm.wasmPaths = {'ort-wasm-simd.wasm': url};
      const session = await ort.InferenceSession.create(bytes(model),
          {executionProviders: ['wasm'], graphOptimizationLevel: 'all'});
      const canvas = document.createElement('canvas');
      canvas.width = 147;
      canvas.height = 91;
      const ctx = canvas.getContext('2d', {willReadFrequently: true});
      const image = ctx.createImageData(canvas.width, canvas.height);
      for (let y = 0; y < canvas.height; y++) {
        for (let x = 0; x < canvas.width; x++) {
          const i = (y * canvas.width + x) * 4;
          for (let c = 0; c < 3; c++) image.data[i + c] = (17 * x + 23 * y + 79 * c) % 256;
          image.data[i + 3] = 255;
        }
      }
      ctx.putImageData(image, 0, 0);
      const rgb = [];
      const wrapper = {
        inputNames: session.inputNames, outputNames: session.outputNames,
        run(feeds) {
          const data = feeds.rgb.data;
          for (let i = 0; i < data.length; i++) rgb.push(Math.round(data[i] * 255));
          return session.run(feeds);
        }
      };
      await Verifier.score(wrapper, canvas, []);
      const proposals = boxes.map(box => ({box}));
      await Verifier.score(wrapper, canvas, proposals);
      URL.revokeObjectURL(url);
      return {rgb, probs: proposals.map(p => p.verify)};
    }, {
      model: fs.readFileSync(modelPath, 'base64'),
      wasm: fs.readFileSync(path.join(dist, 'ort-wasm-simd.wasm'), 'base64'),
      boxes: fixture.boxes
    });
    const digest = createHash('sha256').update(Buffer.from(out.rgb)).digest('hex');
    assert.equal(digest, fixture.digest);
    const maxError = Math.max(...fixture.probs.map((p, i) => Math.abs(p - out.probs[i])));
    assert(maxError < 2e-5, 'Browser probability difference: ' + maxError);
    console.log('Chrome WASM verified', out.probs.length, 'identical RGB patches, max score difference', maxError);
  } finally {
    await browser.close();
  }
}
check().catch(err => {console.error(err); process.exitCode = 1;});
