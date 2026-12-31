# Dense Scout inference

The browser runs the six-level Scout U-Net on the CPU using WebAssembly SIMD.
Each instance has its own weights and working memory. It returns one map per
output channel. The task decoder interprets those maps as classes, boundaries
or other learned quantities.

## Rebuild

Run this command from the directory containing `engine.c` using Zig 0.13.0.
The quotes around the linker flags also work in PowerShell.

```sh
zig cc -target wasm32-freestanding -O3 -msimd128 -ffp-contract=off -fno-builtin -nostdlib "-Wl,--no-entry" "-Wl,--export-memory" "-Wl,--strip-all" engine.c -o engine.wasm
```

The reference build is 7,302 bytes. Its SHA-256 digest is
`48592e2b861f28a670dd0949315a90199d537ea0d3761da6c27509f67dcf9950`.
It has zero imports and uses 75,104,256 bytes of linear memory per network.

## Pack a trained network

The model must have the Scout topology. The encoder has widths 8, 16, 24,
40, 64 and 80. Each stage applies two 3×3 convolution, batch normalization
and ReLU blocks. A 2×2 max pool precedes each stage after the first. Each
decoder stage uses a 1×1 reduction block, nearest-neighbor upsampling,
concatenation with the encoder skip in that order, then two 3×3 blocks.
The final biased 1×1 convolution maps eight features to K outputs, where
1 ≤ K ≤ 16. The head has no activation.

```python
from pathlib import Path
from export import pack

# model is a Scout network with its trained state dictionary already loaded.
Path("model.f16").write_bytes(pack(model))
```

The exporter folds batch normalization into a copy of the network. The
file contains little-endian binary16 coefficients in forward order. Each
convolution stores its biases then filters arranged as
`[output block, kernel row, kernel column, input, 8 lanes]`. The head
stores K biases followed by K rows of eight weights. The exact byte count
is `2 * (387568 + 9 * K)`. The caller must supply the matching channel
count and model. The file has no header.

## Run in a classic worker

```js
importScripts('net.js');
async function analyze(wasmBytes, weightsBytes, K, rgba, width, height) {
  const net = await SevenNet.create(wasmBytes, weightsBytes, K);
  return net.run(rgba, width, height);
}
```

Use `const SevenNet = require('./net.js')` in Node.js. Initialize once
per model and reuse the returned network for successive photos or tiles.
Both model and engine may be supplied as ArrayBuffers or byte views.
The caller supplies all data. The module performs no file or network requests.

Input is interleaved RGB or RGBA in a Uint8Array or Uint8ClampedArray.
Each side must be 1–608 pixels. Alpha is ignored. The runner centers the
image inside a square whose side is the longer side rounded up to a multiple
of 32. It mirrors the border including the edge pixel, as in NumPy
`pad(mode="symmetric")`. For odd padding, the extra pixel goes on the
right or bottom. Each RGB value is normalized as `(value / 255 − 0.40) × 4`.

The runner expands coefficients to float32, computes raw logits, removes the
padding and returns an array of K independent Float32Arrays. Access pixel
(x, y) as `scores[channel][y * width + x]`. Subsequent runs reuse internal
scratch memory and leave previously returned arrays unchanged.

## Numerical checks

Six seeded random models tested 1, 3, 6, 8, 10 and 16 output channels on
images from 1×1 to 608×608, including odd rectangular sizes. The maximum
absolute logit difference was 2.39 × 10⁻⁷ or less against PyTorch with
folded binary16 parameters converted back to float32. Against the original
float32 models it was below 2.5 × 10⁻⁴. These checks cover arithmetic and
layout. They do not measure segmentation quality.

This short Node.js check verifies the model layout, channel order, negative
logits and output dimensions without any trained weights.

```js
const fs = require('node:fs');
const assert = require('node:assert/strict');
const SevenNet = require('./net.js');
(async () => {
  const weights = Buffer.alloc(2 * (387568 + 2 * 9));
  weights.writeUInt16LE(0x3c00, 2 * 387568); // +1
  weights.writeUInt16LE(0xbc00, 2 * 387569); // -1
  const net = await SevenNet.create(fs.readFileSync('engine.wasm'), weights, 2);
  const maps = net.run(new Uint8ClampedArray(13 * 39 * 4), 13, 39);
  assert.equal(maps.length, 2);
  maps.forEach((plane, c) => {
    assert.equal(plane.length, 13 * 39);
    assert(plane.every(x => x === (c ? -1 : 1)));
  });
})();
```
