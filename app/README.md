# Build the offline browser app

For seven views of maize and weeds without a kit, [open the field tool](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html). Its [models and benchmarks](../seven/README.md) are independent of this offline application.

**Field Scout Pro v1.1** replaces the tiny-weed detector with YOLO11s-seg and adds three review settings. The seven-view app still uses eleven ONNX models. The public source includes the interface, preprocessing, model orchestration, mask decoding and export code. The full model files remain separate under the [project’s distribution terms](../docs/rights.md). The [public photo analyzer](https://konlavachmengsuwan.github.io/Field-Scout-Pro/analyze.html) uses its own compact segmenters and works without a kit.

Already have the v1.1 offline application? Open `Field-Scout-Pro-v1.1.html` directly in desktop Chrome or Edge. It contains the models, runtime and component notices. The instructions below are for rebuilding the page from your own authorized files.

## Build v1.1 with the Model B detector

1. In desktop Chrome or Edge, open [Run all seven field views](https://konlavachmengsuwan.github.io/Field-Scout-Pro/#load) and choose **Choose v1.0 kit**. Select `Training/Field-Scout-Detail-Models-and-Tests.zip` from v1.0.
2. Once verification finishes, choose **Add v1.1 detector**. Select `Training/trained/B.onnx` from v1.1. The browser checks the detector against [the Model B manifest](v11/detector.json) and uses it in place of the earlier tiny-weed model. The two file pickers read locally. Neither file is uploaded.
3. Choose **Open Field Scout Pro v1.1** or **Save offline app**. Keep the saved file private. The app can also run without an internet connection.

Alternatively, run this command from the repository root with Python 3.10 or later. Adapt both input paths to your local copies. Replace the output option with `--check` to validate the inputs without creating an HTML file.

```sh
python app/build.py "../Field Scout Pro v1.0/Training/Field-Scout-Detail-Models-and-Tests.zip" --detector-v11 "../Field Scout Pro v1.1/Training/trained/B.onnx" -o "../Field-Scout-Pro-v1.1.html"
```

The verified v1.1 build is approximately 226 MB. With the original inputs, the browser builder and Python builder produced the same bytes as the offline release. The v1.1 HTML has SHA-256 `b2caf8bed09d654b6b954d1acd9c911e1212e0faac0b016b47aac440f0178a89`. The two builders share the [v1.1 interface](v11/ui.html) and [decision rules](v11/detail.js), the original [asset inventory](assets.json) and the [image processing pipeline](browser.js).

### Review tiny weeds

Keep all five scanning switches on, including **Detail scan**. Choose **Open photos**. The first run initializes the models. The **Tiny weeds** menu changes which candidate detections survive without rerunning inference. Start with **Standard**. Choose **Fewer alerts** to prioritize precision or **Wider search** to investigate possible misses. **Balanced** restores the default filters. **Inspect tiny weeds** cycles through predicted weed boxes below 30 pixels on their long side. A small box does not establish a plant’s distance from the camera.

Field CSV files include `app_version`, `tiny_model` and `tiny_filter`. Model B records `standard`, `strict` or `wide` as the active setting. Disabling **Detail scan** sets the last two fields to `off` and returns to the earlier Multi-Crop pipeline. To run v1.0 Detail, open the ZIP-only build below. [Compare the operating points](../docs/model-specifications.md#e-v11-tiny-weed-review).

## Build from the original Detail kit in a browser

Open the project's [HTML page](https://konlavachmengsuwan.github.io/Field-Scout-Pro/) locally in desktop Chrome or Edge. Choose the original `Field-Scout-Detail-Models-and-Tests.zip` from the v1.0 Training folder. Save the resulting HTML file outside the repository. This route needs no Python installation. The [browser builder](kit.js) checks the original archive's size and SHA-256 before reading the ZIP directory, then verifies each selected asset. A repacked archive will fail the first check.

## Build from the original Detail kit with Python

Use Python 3.10 or later. The reference build used Python 3.12. Run these commands from the repository root, replacing the ZIP path with your local path. Leave the ZIP intact.

```sh
python app/build.py "../Training/Field-Scout-Detail-Models-and-Tests.zip" --check
python app/build.py "../Training/Field-Scout-Detail-Models-and-Tests.zip" -o "../Field-Scout-Pro.html"
```

The builder reads only the 16 entries listed in [assets.json](assets.json). It verifies sizes and SHA-256 hashes, then writes a new self-contained HTML file of about 187 MB. It refuses to overwrite a file. Choose an output path outside the repository. The generated page contains the supplied weights, runtime and license texts. **Keep the generated page local.** Check the applicable terms before sharing any assets or derived builds.

Open the generated file in desktop Chrome or Edge. Choose **Open photos** to analyze up to 24 overhead photos, or **Plant ID & leaves** for a single crop or weed close-up. The first scan initializes all models and can take longer. Use **Export** to save tables or images before changing batches. The interface starts with an empty photo picker. [Read the methods and limitations](../docs/methods.md) before interpreting counts.

## Build from local assets

A folder can replace the ZIP. Put all files directly in the folder or preserve their paths from the manifest. Use these exact runtime files from ONNX Runtime Web 1.17.3 and the corresponding license files.

- `ort.wasm.min.js` and `ort-wasm-simd.wasm`
- `ORT_LICENSE.txt`, `YOLO_LICENSE.txt` and `Apache-2.0.txt`
- All eleven ONNX files listed below

```sh
python app/build.py "../scout-assets" -o "../Field-Scout-Pro.html"
```

For trusted, independently retrained ONNX exports, append `--custom-models` to the directory command. This relaxes the size and hash requirements for **ONNX files only**. Runtime and license files must still match the manifest byte for byte. The builder prints custom model hashes but cannot verify their tensor shapes, class order or accuracy. The release measurements apply to the original models.

## Model compatibility

Every model takes one square RGB tensor in NCHW order, with batch size 1 and float32 pixels scaled to 0–1. Use self-contained models compatible with the pinned WebAssembly runtime. Preserve preprocessing, label order and output order.

| ONNX filename | Side (px) | Expected output |
| --- | ---: | --- |
| `field.onnx` | 960 | Crop and weed masks |
| `distance.onnx` | 1,280 | Crop and weed masks |
| `tiny.onnx` | 672 | Crop and weed masks per window |
| `leaf.onnx` | 704 | One leaf class for sugar beet |
| `close.onnx` | 352 | One leaf class for weed close-ups |
| `multicrop.onnx` | 1,024 | Eight crops and weed |
| `overlap.onnx` | 1,280 | Eight crops and weed |
| `multi.onnx` | 1,216 | Eight crops and weed |
| `potato.onnx` | 1,024 | Eight crops and weed |
| `refine.onnx` | 1,024 | One spatial logit map at input resolution |
| `identity.onnx` | 224 | Four outputs in order, of lengths 12, 12, 5 and 8 |

The nine segmentation models use YOLO11 outputs before non-maximum suppression. In v1.0, all nine used YOLO11n-seg. In v1.1, the tiny-weed slot uses YOLO11s-seg. The first tensor has shape `[1, 4 + classes + 32, candidates]`, followed by mask prototypes `[1, 32, side/4, side/4]`. Both tiny-weed models use `[1, 38, 9261]` and `[1, 32, 168, 168]`, with crop first and weed second. The eight-crop models follow [labels.json](labels.json) with weed last. The identification model's four outputs cover close-up weed names, field weed names, crop checks and crop names. See [browser.js](browser.js) for how scores are interpreted and the [v1.0](settings.json) and [v1.1](v11/settings.json) configurations for the thresholds.

## Troubleshooting

- **Missing input or hash mismatch.** Check the filename and exact release in the manifest. Preserve original bytes, including text line endings.
- **No result on the first scan.** Try one JPEG or PNG in a fresh desktop browser tab. Ensure WebAssembly SIMD is available and the computer has enough free memory.
- **Scores differ with replacement weights.** Reassess decision thresholds using your own validation set and evaluate on separate recording sessions. See [training and reproducibility](../docs/training.md).
