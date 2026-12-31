# Analyze your own photo

For individual plants, leaf masks and plant–leaf links, [open the seven-view tool](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html). It uses [independently trained models](../seven/README.md). This page describes the cover analyzer.

[Open the photo analyzer](https://konlavachmengsuwan.github.io/Field-Scout-Pro/analyze.html) in a recent browser. Select **Green cover**, **Sugar beet & weeds** or **Maize & weeds**. Then choose **Open field photo**. Switching crop modes runs a different neural network. Choose the crop you actually planted.

**Which view should I trust?** Compare the mask with the original. Teal shows the selected crop. Orange marks possible weed pixels. Green cover measures all visible green areas together. Shadows, soil color, stress, plant residue and unrepresented crops can change the results. Always check suspected weeds on site before making management decisions.

## What runs in your browser

- **Green cover** scores pixels by `2 × green − red − blue`. The default score cutoff is 25 with green at least 16 on an 8-bit scale. It works across crops without trying to distinguish weeds. [Filter evaluation](green_cover.md).
- **Sugar beet & weeds** uses a separate research model trained only on PhenoBench RGB and semantic labels. Use an overhead photograph of a sugar beet row. This model is for noncommercial evaluation.
- **Maize & weeds** uses a model trained on the RGB channels of WeedsGalore. Use a straight-down view spanning roughly 1.5 m. The data came from a multispectral drone over one field. An ordinary phone can capture different colors. Its accuracy on phone photos is unknown.

Each model loads automatically on selection. A browser with WebAssembly SIMD support runs the model on the device. Each model is 775,190 bytes plus a shared 8,007-byte engine. No account, server inference or separate model kit is required. GitHub Pages serves static files and [logs normal site requests](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages). The analyzer does not send photos, names or predictions to the site. Loading an example replaces the current image. Save the results before leaving.

The input limit is 32 MB and 50 megapixels. The display and green cover calculation keep at most 2,048 pixels along the long edge. The network input uses 512 pixels for beet and 600 for maize. Aspect ratio is preserved. Reflected padding extends the input to a square with sides divisible by 32. The result is cropped back to the analysis area.

**Exports.** The CSV gives the original dimensions, analysis grid dimensions, class IDs, pixel counts and cover percentages. Cover is a fraction of image area. Converting that fraction to square meters requires independent scale calibration. The overlay and color mask PNGs use display resolution. The browser enlarges masks by nearest neighbor. The colors in a mask PNG are black for background, teal for the selected crop, orange for possible weeds and light green for visible vegetation in the general mode.

These models estimate semantic masks only. Separate plant counts, individual leaf masks and species suggestions remain features of the [full offline app](../app/README.md).

## How well did it work?

We evaluated the exported half-precision parameters with the same WebAssembly engine used by the website. Intersection over union (IoU) divides correctly overlapping pixels by all pixels in either the prediction or the reference for that class. Scores pool pixels over the indicated split. Coverage error is the average absolute error per photograph, in percentage points.

| Mode and evaluation set | Class | Pixel IoU | Precision | Recall | Cover error |
|---|---|---:|---:|---:|---:|
| PhenoBench validation, 771 images | Sugar beet | 94.44% | 96.38% | 97.92% | 0.18 |
| Same photos | Weed | 64.78% | 78.81% | 78.44% | 0.10 |
| WeedsGalore test, 26 images | Maize | 58.32% | 63.78% | 87.21% | 0.75 |
| Same photos | Weed | 65.65% | 77.13% | 81.51% | 0.73 |
| PhenoBench validation, 771 images | All vegetation, green rule | 92.68% | 96.42% | 95.98% | 0.24 |

The maize model found many labeled maize pixels but also colored too much of the scene as maize. Its average signed maize cover error was +0.73 points. The small test split cannot establish performance at other farms. The green comparison uses native 1,024 × 1,024 images. Beet evaluation uses 512 × 512 area-averaged RGB data with one semantic label sampled at each 2 × 2 block's lower right pixel. Different browser decoders and resize filters may change individual results.

The sugar beet field example is excluded from all 771-photo evaluations. The maize example is from the separate validation split. We chose the training schedules in advance and used the final epoch for both models. The 231-case Multi-Crop comparison concerns the older full kit. None of its scores measure these new networks.

[Beet measurements](beet-metrics.json) · [Maize measurements](maize-metrics.json) · [Green cover measurements](green_cover.json)

## Training and verification

We trained each network from scratch with the same initialization seed (5289) and no transferred weights. See [Materials and Methods](../docs/materials-and-methods.md#semantic-segmentation-in-the-public-analyzer) for the architecture, loss and evaluation protocol. Neither uses the YOLO or DINOv2 checkpoints, CropAndWeed data or vendor inference code. Each six-level encoder–decoder has 388,515 trainable parameters. Channel widths are 8, 16, 24, 40, 64 and 80. Blocks use 3 × 3 convolutions, batch normalization and ReLU. The decoder uses skip connections and nearest-neighbor upsampling.

| Setting | Sugar beet | Maize |
|---|---:|---:|
| Training images | 1,407 | 104 |
| Epochs | 36 | 150 |
| Random crop | 320 × 320 | 320 × 320 |
| Batch size | 16 | 16 |
| Peak learning rate | 0.003 | 0.003 |
| Seed | 5289 | 5289 |

Both runs used AdamW, one-cycle scheduling, mixed precision, random crops, flips, transposition, brightness, gamma and color adjustments. The loss combines weighted cross-entropy and a foreground Dice term. [Sugar beet training log](beet-curve.csv) · [Maize training log](maize-curve.csv).

Training used Python 3.12, PyTorch 2.8.0 with CUDA 12.8, NumPy 1.26.4 and OpenCV 4.11.0. Use a separate working directory and independently obtained datasets. GPU results can vary. From the `scout` directory, replace the example paths below with writable paths and the two licensed archives.

```sh
python make_beet.py /data/PhenoBench.zip /work/beet
python make_maize.py /data/weedsgalore-dataset.zip --out /work/maize
python train.py beet /work/beet
python train.py maize /work/maize
python export.py /work/beet/model.pt /work/beet.f16
python export.py /work/maize/model.pt /work/maize.f16
```

The following Node.js 24 commands evaluate the published weights on the prepared arrays. To evaluate new exports, put the new weights in a separate copy of the `scout` folder next to `runner.js`. The evaluation reports contain aggregate counts and metrics.

```sh
node evaluate.cjs beet /work/beet/val.npy 4
node evaluate.cjs maize /work/maize/test.npy 4
```

The exporter folds batch normalization into the convolution kernels, then packs the parameters as little-endian binary16. The worker expands them to float32 and uses a small custom WebAssembly implementation. To rebuild with Zig 0.13.0 in a POSIX shell, run the following command.

```sh
zig cc -target wasm32-freestanding -O3 -msimd128 -ffp-contract=off -fno-builtin -nostdlib -Wl,--no-entry -Wl,--export-memory -Wl,--strip-all engine.c -o engine.wasm
```

To test the models locally, serve the repository root over HTTP, for example with `python -m http.server 8000 --bind 127.0.0.1`. Open `http://127.0.0.1:8000/analyze.html`. Direct file opening can block workers and local model requests.

## Data and terms

- [PhenoBench 1.1](https://www.phenobench.org/dataset.html), Weyler et al., IEEE T-PAMI 2024. The archived training copy specifies [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The archived terms apply to the beet model offered here for noncommercial research. The current website lists different terms. See the [rights notes](../docs/rights.md).
- [WeedsGalore](https://doidata.gfz.de/weedsgalore_e_celikkan_2024/README.md), Ekin Celikkan, Timo Kunzmann, Yertay Yeskaliyev, Sibylle Itzerott, Nadja Klein and Martin Herold, WACV 2025, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We converted the RGB bands to 8 bits, merged weed classes and used the [official split](https://github.com/GFZ/weedsgalore).

These terms and acknowledgments cover the indicated material. The project claims no rights over photographs you select.
