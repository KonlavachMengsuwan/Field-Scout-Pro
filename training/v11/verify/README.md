# Candidate E · Tiny weed proposal verification

The verifier evaluates a square RGB patch around each detection from candidate D. It estimates the probability of three classes in the order background, crop and weed. The application receives the weed score and applies its own decision rule. The verifier preserves the proposed boxes and masks. It cannot recover weeds missed by the detector.

## Reproduce the verifier

Run these commands from the v1.1 working directory using the project's Python environment. The training command requires the restored image and mask files, the source manifests under `kit/work`, and the `hard/background.json` produced by `mine.py` from candidate C. The smoke check runs entirely on CPU. Add `--browser` to that check if Chrome, Node.js and Playwright are available.

```sh
python verify/train_verifier.py --smoke
python -u verify/train_verifier.py
```

Training defaults to `cuda:0`. Use `--device cpu` to train on CPU or `--workers 2` to limit the number of threads decoding the training images. The command refuses to overwrite an existing checkpoint or ONNX model. To regenerate the ONNX file from the saved model, run `python verify/train_verifier.py --export`.

| Output | Contents |
|---|---|
| `trained/E.pt` | Final PyTorch state dictionary and training metadata |
| `trained/E.onnx` | ONNX opset 17 model with dynamic batch size |
| `trained/E.json` | Training patch counts, source counts, seed, versions, hyperparameters and SHA-256 digest of the mined background manifest |
| `trained/E.csv` | Cross-entropy and accuracy on the augmented, resampled training data, learning rate and duration by epoch |

## Training data and sampling

The script selects the training rows from `kit/work/detail/sources.py` before extracting any labels. It checks SHA-256 digests of the image and mask files used. Validation and test annotations play no role in patch construction, optimization or checkpoint choice. The application evaluates the detector and verifier together in a separate step.

Supported crop and weed annotations enter the sampling pool if the shorter side is at least 4 pixels, the longer side is at most 80 pixels and the corresponding class occurs in the semantic mask inside the box. Annotations with a longer side of at most 46 pixels receive twice the sampling weight of larger annotations within their class.

Candidate C supplies false weed detections from the training split. The mining code requires a zero-valued semantic mask throughout each background box and excludes boxes intersecting an annotation. The verifier checks training membership and the zero-valued mask again. If fewer than 4,096 unique mined backgrounds are available, the script attempts to fill the gap with random background patches. It draws their sizes from eligible training annotations up to 46 pixels. The surrounding square must be free of annotations and nonzero mask pixels. Mined boxes receive three times the weight of random backgrounds.

Each epoch contains 8,192 draws with replacement per class. The script shuffles all 24,576 examples before dividing them into 96 batches of 256. The fixed random seed is 993. Different accelerators and library versions may produce slightly different numerical results.

## Image processing and optimization

1. Round the proposal coordinates to integers. Center a square on the box with side length twice the larger of 8 pixels and the longest box edge.
2. Resize to 48 × 48 with half-pixel bilinear interpolation and border replication. Round each RGB channel to the nearest byte and divide by 255. The Python and JavaScript implementations use the same integer interpolation weights.
3. During training, sample a full-circle rotation, a reflection with probability 0.5, a sampling scale from 0.84 to 1.16 and per-axis translation up to 6% of patch width. Add a common gain perturbation up to ±18%, channel-specific gain perturbations up to ±5.5% and a global brightness shift up to ±0.05. Clip values to the interval [0, 1].
4. The network applies `(RGB - 0.4) × 4`, followed by seven 3 × 3 convolution, batch normalization and ReLU blocks with 16, 24, 32, 32, 48, 64 and 80 channels. The strides are 2, 1, 2, 1, 2, 1 and 2. The 3 × 3 × 80 feature map feeds a flattened classifier with dropout of 0.2 and three logits. The network contains 110,323 trainable parameters.
5. Fit from random initialization for 14 epochs with cross-entropy, AdamW and weight decay of 0.001. The one-cycle cosine schedule starts at 0.0002, peaks at 0.002 after the first 10% of steps and decays to approximately 0.00002. Export the final epoch and check PyTorch against ONNX Runtime for batches of 1, 3 and 32.

## Browser use

After loading `verifier.js`, pass the ONNX Runtime Web session, the source canvas and an array of proposals to the scorer. Boxes use pixel coordinates in that canvas. The scorer processes up to 32 proposals at a time and stores the softmax probability of the weed class in each proposal's `verify` field.

```js
const proposals = [{box: [810, 410, 831, 436]}];
await Verifier.score(session, canvas, proposals);
console.log(proposals[0].verify);
```

Because sampling changes class frequencies, the score is not a calibrated estimate of weed prevalence in a field. Measure the effect on false positives and missed weeds with the complete detection pipeline. The optional browser smoke check compares 36 synthetic RGB patches and their scores with Python, including boxes near image boundaries and a partial final batch. It checks implementation consistency only.
