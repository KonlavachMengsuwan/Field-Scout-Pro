# Training and reproducibility

## Field Scout Pro v1.1

The [v1.1 training guide](../training/v11/README.md) provides the five candidate logs, environment and replay command. The new tiny weed model uses COCO-initialized YOLO11s-seg. The remaining ten components carry over from v1.0. For the selection criteria, augmentation, mining and patch classifier, see the [tiny weed study](materials-and-methods.md#v11-tiny-weed-study). For inference alone, see [Build v1.1](../app/README.md).

## Reproduce the original v1.0 specialists

See [Materials and Methods](materials-and-methods.md) for the study design and [model specifications](model-specifications.md) for the complete sequence of training and calibration steps.

The v1.0 Detail release fine-tunes two YOLO11n-seg models from the preceding field and multi-crop checkpoints. The commands below require the **separate v1.0 training kit**, including all four archives, the data directory and the starting weights. A public checkout alone cannot run these experiments.

## What the models saw

| Setting | Tiny weeds | Potato review |
| --- | --- | --- |
| Starting checkpoint under `work/` | `distance/trained/distance.pt` | `multi/trained/multi.pt` |
| Output classes | Crop, weed | Eight crop groups, weed |
| Training / ONNX input side | 608 / 672 px | 768 / 1,024 px |
| Epochs / batch size | 17 / 18 | 19 / 13 |
| Initial learning rate | 0.00065 | 0.00045 |
| Seed | 993 | 865 |
| Exported checkpoint | Best on validation | Last epoch |

**Tiny weeds.** The training set contains 2,151 windows from 1,237 field photos, including 275 windows without labeled tiny weeds. The sampler uses sides of 428–712 pixels for training and 592 pixels for validation. The 184 validation windows come from 145 photos. Repeated views of a plant are correlated.

**Potatoes.** The 1,088 training images comprise 97 originals with 343 labeled potatoes, 291 zoomed views, 310 composites, 155 weed backgrounds and 235 other-crop images. Validation uses 145 original photos with seven labeled potato plants in total. Both specialists use approximate instance masks derived from boxes and semantic annotations.

## Optimization and calibration

The release script uses AdamW with cosine decay (`lrf=0.08`), one warm-up epoch, initial bias learning rate 0.001, patience 17, mixed precision, two workers and RAM caching. Augmentation uses mosaic probability 0.14, independent horizontal and vertical flips at 0.5 each, rotation up to 19°, scale gain 0.28 and HSV gains 0.016/0.42/0.30. Mask settings are `mask_ratio=4` and `overlap_mask=False`. Fixed-shape ONNX exports use opset 17. The application handles duplicate suppression.

The recorded tiny run resumed after epoch 14. Its elapsed-time column restarts at epoch 15. The corrected script uses `close_mosaic=0` and `deterministic=False`. Expect variation even with the recorded seeds.

After fitting, the pipeline tuned thresholds on 204 validation photos, including the 145 used during fitting. Only four contained potatoes, all from one recording session. Calibration evaluates candidates before final mask competition. The [browser comparison](methods.md) uses separate test sessions to judge the complete system.

## Repeat the experiment on Windows

The reference setup used Python 3.12, PyTorch 2.8.0+cu128, Ultralytics 8.3.228, ONNX 1.17.0, an RTX 4070 SUPER, Node.js 24.15, Playwright 1.62.1 and installed Chrome. See the kit's `Training/requirements.txt` for Python versions. Allow at least 8 GB for restoration plus training space.

Start PowerShell in the kit's `Training` folder with the environment active. Use a fresh, writable destination on NTFS. Keep the original kit intact because training replaces working checkpoints.

```powershell
python Restore.py --verify
python Restore.py ../../scout-run
Set-Location ../../scout-run

# Recalculate published metrics from saved browser exports before training
python Run.py work/detail/eval/score.py

# Prepare data, fine-tune and calibrate, compare both apps, check the interface
python Run.py work/detail/train_detail.py --only stage
python Run.py work/detail/train_detail.py --only train
python Run.py work/detail/train_detail.py --only test
python Run.py work/detail/train_detail.py --only qa
```

For provenance, inspect `stage_tiny.py`, `stage_potato.py`, `train.py`, `trained/*.csv` and `calibrate.cjs` under `work/detail/` in the restored copy. The kit's `Reproduction.txt` records the release procedure.
