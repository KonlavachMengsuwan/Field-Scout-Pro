# Training the two Detail models

For the current release, see [Training the v1.1 tiny weed detector](v11/README.md). It covers all five candidates, the retuned v1.0 control and the locked comparison. The following instructions reproduce the two earlier v1.0 specialists.

The final Field Scout Pro v1.0 experiments asked two questions. Can a closer view recover weeds lost when a full image is resized? Can a model trained on groups of potato plants separate neighboring plants without counting the same plant twice?

This directory contains the project scripts for those experiments, the original training curves and aggregate validation records. **Two checks run directly from this repository.** Training and browser evaluation require the separately held v1.0 Training kit, including earlier checkpoints and licensed field data.

## Run the public checks

From the repository root, use Python 3.12 and Node.js 24. Both commands use only standard libraries.

```sh
python training/check_records.py
node training/detail/qa/unit.cjs
```

The [record check](check_records.py) checks epoch order, training totals, threshold settings and metric arithmetic. The [synthetic test](detail/qa/unit.cjs) creates small masks in memory. It checks the 30-pixel boundary, duplicate removal, neighboring crops, uncertain predictions and the preservation of existing masks when a proposed plant is rejected. Neither check runs a neural network.

## How the experiments worked

| Setting | Tiny weeds | Potato groups |
|---|---:|---:|
| Starting checkpoint in the kit | `distance.pt` | `multi.pt` |
| Training views | 2,151 | 1,088 |
| Validation views during fitting | 184 | 145 |
| Epochs | 17 | 19 |
| Batch size | 18 | 13 |
| Training input, pixels per side | 608 | 768 |
| Export input, pixels per side | 672 | 1,024 |
| Initial learning rate | 0.00065 | 0.00045 |
| Training seed | 993 | 865 |
| Checkpoint exported | Best validation checkpoint | Final checkpoint |

[Tiny-weed sampling](detail/stage_tiny.py) selects targets whose **longer** bounding-box side is below 30 pixels in the source image. It draws windows from 1,237 training photos, including 275 controls without a tiny target. The two classes are crop and weed. A small box says little about physical distance or species.

[Potato sampling](detail/stage_potato.py) combines 97 potato photos, 291 zoomed views, 155 backgrounds, 310 composites made from real plant cutouts and 235 comparison images containing other crops. The model retains eight crop classes and a weed class. A composite adds a training example without increasing the number of independent field observations.

[Source selection](detail/sources.py) excludes final test sessions. The scripts derive instance masks from semantic labels and boxes, which can introduce errors where plants overlap. [Training](detail/train.py) uses AdamW with cosine decay, one warm-up epoch, mixed precision, flips, rotation and mosaic augmentation. Exports use ONNX opset 17 with fixed input sizes.

## Reading the evidence

The [tiny-weed CSV](records/tiny.csv) and [potato CSV](records/potato.csv) contain one row per epoch. `B` denotes boxes and `M` masks. The mAP50–95 columns summarize mean average precision across overlap thresholds from 0.50 to 0.95. The tiny-weed run resumed after epoch 14, so its elapsed time restarts at epoch 15. Use epoch number for the horizontal axis. Even with the recorded seeds, training is stochastic.

[Window counts](records/tiny-summary.json) and [potato example counts](records/potato-summary.json) describe the material used during fitting. [Browser validation](detail/val.cjs) then ran each specialist on 204 validation photos. [Calibration](detail/calibrate.cjs) selected [thresholds](records/config.json) using one-to-one box matches at intersection over union of at least 0.50. [The validation totals](records/validation.json) summarize candidates before final mask assignment. Only nine labeled potatoes appeared in calibration, including four in overlapping boxes. Use the separate held-out field results in the [project report](../README.md) to judge the complete application.

## Reproduce with the local v1.0 Training kit

Use a fresh working copy outside the public repository. The kit supplies the split manifests, images, annotations, earlier Field Scout modules, browser runtime, model weights, test harness and app builder. Its restore program verifies all four local archives, including PhenoBench for the earlier models. The two specialist runs use CropAndWeed. A download of that dataset alone lacks the earlier checkpoints and split manifests.

The reference setup used Windows x64, Python 3.12.16, CUDA-enabled PyTorch 2.8.0, Ultralytics 8.3.228, Node.js 24.15, Playwright 1.62.1 and installed Chrome. Use a CUDA-capable NVIDIA GPU for training. In a clean Python environment, start in the **kit's** `Training` directory, where `Restore.py` and `requirements.txt` are located.

```powershell
python -m pip install -r requirements.txt
python Restore.py
Set-Location -LiteralPath 'Working copy'
npm install --no-save playwright@1.62.1
```

The restored kit already contains the original scripts. To experiment with edits here, merge only the changed files under `detail/`, `multi/`, `overlap/` or `cropcount/` into the matching directories under `Working copy/work/`. For example, `training/detail/train.py` maps to `work/detail/train.py`. Preserve the other files. Leave `records/` unchanged as the published reference.

From `Working copy`, the following commands stage the images, fine-tune both models, calibrate them, test the rebuilt browser app and run interface checks. **Training replaces both specialist checkpoints in the working copy.** Keep the original kit intact.

```powershell
python Run.py work/detail/train_detail.py --only stage
python Run.py work/detail/train_detail.py --only train
python Run.py work/detail/train_detail.py --only test
python Run.py work/detail/train_detail.py --only qa
```

The [driver](detail/train_detail.py) supports `--jobs 2` to reduce concurrent browser work. Check `work/detail/trained/` for the new curves and exports. After retraining, run the test command before reporting results. The archived results describe only the released weights.

## Provenance and reuse

These are Field Scout project scripts. Line endings were normalized, [the browser probe](detail/probe.py) now uses the restored runtime without a computer-specific fallback, and the synthetic test uses placeholder labels. The public checks require no private files. Keep restored archives, generated examples, local HTML builds and model exports outside this repository.

The training imagery comes from [Steininger et al., CropAndWeed, WACV 2023](https://github.com/cropandweed/cropandweed-dataset) via [Voxel51](https://huggingface.co/datasets/Voxel51/CropAndWeed). Review the [dataset terms](https://raw.githubusercontent.com/cropandweed/cropandweed-dataset/main/LICENCE) for noncommercial use and restrictions on redistribution. The earlier models use [Ultralytics YOLO](https://www.ultralytics.com/license) and [DINOv2](https://github.com/facebookresearch/dinov2#license). Browser evaluation uses [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE). Obtain these dependencies separately under their respective terms.
