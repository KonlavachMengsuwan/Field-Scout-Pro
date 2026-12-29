# Build the offline browser app

This folder contains the Field Scout Pro v1.0 browser interface, preprocessing, model orchestration, mask decoding and export code. **The v1.0 pipeline needs separate assets.** The [compact public analyzer](../analyze.html) runs independently with its included models. You need eleven compatible ONNX files, ONNX Runtime Web and component notices. Supply them locally using either option below. No example photos, training data, Python packages or web server are needed.

## Build from the original Detail kit in a browser

Open the project's [HTML page](../index.html) locally in desktop Chrome or Edge. Choose the original `Field-Scout-Detail-Models-and-Tests.zip` from the v1.0 Training folder. Save the resulting HTML file outside the repository. This route needs no Python installation. The [browser builder](kit.js) checks the original archive's size and SHA-256 before reading the ZIP directory, then verifies each selected asset. A repacked archive will fail the first check.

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

The nine segmentation models use YOLO11n-seg outputs before non-maximum suppression. The first tensor has shape `[1, 4 + classes + 32, candidates]`, followed by mask prototypes `[1, 32, side/4, side/4]`. The eight-crop models follow [labels.json](labels.json) with weed last. The identification model's four outputs cover close-up weed names, field weed names, crop checks and crop names. See [browser.js](browser.js) for how scores are interpreted and [settings.json](settings.json) for the v1.0 thresholds.

## Troubleshooting

- **Missing input or hash mismatch.** Check the filename and exact release in the manifest. Preserve original bytes, including text line endings.
- **No result on the first scan.** Try one JPEG or PNG in a fresh desktop browser tab. Ensure WebAssembly SIMD is available and the computer has enough free memory.
- **Scores differ with replacement weights.** Reassess decision thresholds using your own validation set and evaluate on separate recording sessions. See [training and reproducibility](../docs/training.md).
