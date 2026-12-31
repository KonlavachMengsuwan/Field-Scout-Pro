# Training the v1.1 tiny weed detector

Field Scout Pro v1.1 keeps ten components of the original field application and replaces its tiny weed detector with **B**, a fine-tuned YOLO11s-seg model. The study also recalibrated the original model and trained four alternatives. The three release settings share B’s weights.

[Study design and hyperparameters](../../docs/materials-and-methods.md#v11-tiny-weed-study) · [Results and uncertainty](../../docs/results-and-discussion.md#v11-compared-with-v10) · [Application build](../../app/README.md) · [Anonymous test records](../../data/v11/README.md)

## Check the records

From the repository root, `python training/v11/run_study.py` checks the epoch sequences, recorded metric ranges, training window totals and split audit using the Python standard library. The check reads saved logs. To verify the final system comparisons from matched photo counts, run `python analysis/v11.py` with NumPy 1.26.4.

| Candidate | Experiment | Training log |
|---|---|---|
| A | Repeat the smaller model’s fine-tuning schedule | [17 epochs](records/A.csv) |
| B | Start from the larger COCO model, batch 12, learning rate 0.00085 | [17 epochs](records/B.csv) |
| C | Add a stride-4 prediction level to the smaller model | [17 epochs](records/C.csv) |
| D | Continue C with 560 extra training windows centered on false detections | [8 additional epochs](records/D.csv) |
| E | Freeze D and train a patch classifier using crop, weed and background examples | [14 epochs](records/E.csv) |

Detector logs describe validation on image windows. The [full-scene comparison](../../data/v11/summary.json) measures final boxes after the other field models and decision rules have run. Window mAP, patch training accuracy and whole-photo F1 answer different questions.

## Recreate the private experiment

Use the complete, separately held **v1.0 Training** directory with its original `Restore.py`, model archives, training data and checkpoints. Use only inputs you are authorized to process. The B initialization is the [Ultralytics YOLO11s-seg checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-seg.pt). The runner checks its SHA-256 against `1caa81c0195412efa411b632bcfb8c184939dddb6ae41f6a80c41b211ff257c3`.

The study used Windows x64, Python 3.12 and an NVIDIA GPU. Use a dedicated Python environment and install the [recorded packages](requirements.txt) with `python -m pip install -r training/v11/requirements.txt`. Install Node.js, Playwright and a recent desktop Google Chrome supporting `Uint8Array.fromBase64` and `toBase64`. Node must resolve `require('playwright')` **from the external working directory**. Install it in that directory’s parent or set `NODE_PATH` to the containing `node_modules` directory. The script tests module resolution before restoration.

From the repository root, supply all three paths. The working directory must be new and outside the checkout and original release. Allow space for restored datasets, training checkpoints, browser captures and caches.

```sh
python training/v11/run_study.py --training "../Field Scout Pro v1.0/Training" --starter "../yolo11s-seg.pt" --work "../private-study"
```

1. [The runner](run_study.py) restores a private copy and prepares the session lists, reference counts and training windows. The [P2 initializer](arch/init_p2.py) checks the additional feature level.
2. [Detector fitting](fit.py), [mining](mine.py) and [patch training](verify/train_verifier.py) run in dependency order. The [audit](audit_data.py) checks the added examples. [Recorded totals](records/training-audit.json) provide a comparison.
3. [Browser capture](base/cache.cjs) caches shared model outputs. [Candidate capture](capture.py) evaluates the alternate detectors. [Selection and scoring](evaluation.cjs) choose settings on validation photos and freeze the choices before the candidate test comparison. Inspect `evidence/lock.json` and `evidence/test/summary.json` in the working directory.
4. Keep that directory private. It contains licensed data, identifiers, fitted models and intermediate predictions. Only aggregate logs and anonymous post-matching counts accompany this publication.

Training allows nondeterministic GPU operations. A new run can select different checkpoints, weights and decision settings. The public file picker verifies the original release files exactly. For compatible independently trained weights, use the [local build instructions](../../app/README.md) and validate the resulting app before field use.
