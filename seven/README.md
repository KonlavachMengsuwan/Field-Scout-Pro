# Field Scout Pro · Seven views

[Open the browser tool](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html) · [Page source](../field.html) · [Training code](train.py) · [Evaluation code](evaluate.cjs) · [Credits and reuse](SOURCES.md)

**Plant groups** is the default for maize and weeds. It reconnects fragments after plant mask correction. Choose **Review joins** to inspect a group against the original photo. Try **Plant ensemble** for crossing leaves or **Plant context** for small weeds. The optional models showed different strengths in a single field. [Compare the six tested configurations](parents/README.md) and [reproduce the training and selection](parents/training.md).

**Leaf boundaries** retains the preceding plant masks. It combines field training with manual leaf masks from the University of Edinburgh’s PS-Plant dataset. [Compare the two automatic modes](overlap/README.md) and [reproduce the training and testing](overlap/training.md).

**Crowded leaves** remains available. It revises automatic plant masks before separating blades. Use **Inspect neighbors** to review nearby plants without drawing a box. See the [overlap comparison](crowd/README.md) and [training protocol](crowd/training.md).

**Leaf detail** remains available. It adds a model for small leaves and an optional **Isolate plant** tool. Read the [paired mask study](detail/README.md) and [training protocol](detail/training.md).

Choose **Stem links** for the earlier attachment study. It uses the updated masks and adds an estimated leaf base and shared plant junction. See the [interactive example and test results](stem/README.md) and [annotation and training protocol](stem/training.md).

**Updated leaf matching.** [Open the paired comparison and experiment plan](association/README.md) for the new weights and field results. Choose **Original** in the field tool to reproduce the first release described below. The soybean and cotton mode is unchanged.

**How many plants are visible, and which leaves belong to each plant?** The maize and weed tool combines two compact networks to answer those questions from an RGB photograph. A separate mode outlines individual soybean and cotton leaves. The browser runs inference on the visitor’s device.

This is an independent research pipeline. It uses no checkpoints from the full Field Scout Pro v1.1 detector. Its training data, labels and evaluation differ from the [v1.1 tiny weed study](../docs/materials-and-methods.md#v11-tiny-weed-study). The accuracy estimates from that study do not transfer to these models.

## Reading the seven field views

| View | What to inspect |
|---|---|
| Semantic segmentation | Which pixels represent maize, weeds or background? |
| Plant detection | Does each visible plant have one box? |
| Panoptic segmentation | Do neighboring plants have distinct masks and the correct class? |
| Leaf detection | Which visible leaves have a box? |
| Leaf instance segmentation | Does each leaf have its own mask? |
| Hierarchical class-agnostic plant–leaf segmentation | Which leaves belong to the same plant, regardless of category? |
| Hierarchical panoptic segmentation | Which plant owns each leaf, and is that plant maize or a weed? |

The views share predictions. A missed plant can remove all its leaves from the display. Two plants merged into one mask can appear to share leaves. Check the plant outlines before interpreting the leaf count. **Soybean and cotton mode** supports leaf boxes and leaf masks only. Several leaves may come from one plant.

## Data and study design

| Data source | Supervision | Image size, width × height | Training | Validation | Test |
|---|---|---|---:|---:|---:|
| [WeedsGalore](https://github.com/GFZ/weedsgalore), Celikkan et al. (2025) | Maize and weed plant instances, semantic labels | 600 × 600 | 104 | 26 | 26 |
| [SoyCotton v3](https://doi.org/10.6084/m9.figshare.28466636.v3), Segreto et al. (2026) | Soybean and cotton leaf instances | 544 × 408 | 480 | 80 | 80 |

Both datasets use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The counts refer to images. See [data sources and model provenance](SOURCES.md) for the original citations and archive checksums.

**Plant labels.** We retained the [WeedsGalore authors’ spatial splits](https://openaccess.thecvf.com/content/WACV2025/papers/Celikkan_WeedsGalore_A_Multispectral_and_Multitemporal_UAV-Based_Dataset_for_Crop_and_WACV_2025_paper.pdf#page=5), selected the RGB bands, rounded 16-bit values to 8 bits and merged four weed labels. [Preparation](prepare.py) preserves the supplied plant identifiers and reuses the [RGB conversion](../scout/make_maize.py).

**Leaf labels.** The [SoyCotton study](https://doi.org/10.1038/s41597-026-07092-8) supplied 12,411 annotated leaves in 640 photographs. [Our preprocessing](soy.py) rotates portrait images clockwise, resizes the full frame and samples masks at output pixel centers. Where masks overlap, the smaller original mask takes priority, with the larger annotation ID breaking equal-area ties. Separate visible pieces of one leaf retain a common ID.

SoyCotton lacks predefined splits. We grouped similar photographs using a correlation threshold of 0.70 on grayscale thumbnails across rotations, reflections and small translations. We kept each group in one partition and balanced the assignment across soybean-only, cotton-only and mixed scenes. This screen reduces near-duplicate leakage. It cannot establish independence across farms or dates.

**Field leaf adaptation.** WeedsGalore supplies plant masks without individual leaf labels. An AI assistant traced [120 maize blades](blades.json) and [83 weed leaves](broad.json) in training photos. These sketches provide partial supervision and have no expert review. The [adaptation script](adapt.py) clips each sketch to its reference plant and discards regions smaller than 18 pixels. With seed 907, it samples three 352 × 352 windows per marked plant, adds 192 composites with rotated and scaled leaf cutouts, then includes 64 SoyCotton training windows. We masked unmarked vegetation out of the training loss in these field scenes.

## Model fitting and inference

Each [network](train.py) is a six-level U-Net with 388,551 trainable parameters. Its seven output maps encode three class scores, a center score, two displacements toward an instance centroid and a boundary score. These maps support multiple views through a shared [decoder](decode.js).

| Export | Purpose | Initialization | Epochs | Peak learning rate | Seed | Class weights, background first |
|---|---|---|---:|---:|---:|---|
| `field.f16` | Maize and weed plants | Random | 192 | 0.003 | 7149 | 0.45, 1, 1.35 |
| `soy.f16` | Soybean and cotton leaves | Random | 48 | 0.003 | 5167 | 0.55, 1, 1.10 |
| `blade.f16` | Leaves within maize and weed plants | Fitted SoyCotton network | 32 | 0.001 | 7027 | 0.55, 1, 1.10 |

We used 320 × 320 random crops, batches of up to 16, random flips and transposition, intensity and color variation, and occasional Gaussian noise. We trained with mixed precision, AdamW, weight decay 0.005, gradient norm clipping at 3 and a one-cycle schedule with a 10% rising phase. The objective adds weighted cross-entropy, foreground Dice loss, center error, displacement loss and contour loss with coefficients 1, 0.6, 3.8, 0.75 and 0.23, respectively.

The [exporter](export.py) folds batch normalization into convolution weights and stores the final parameters in binary16. The [browser runtime](net.js) mirrors the image borders, computes in float32 and removes the padding. See the [WebAssembly build and numerical checks](engine.md).

The decoder groups connected pixels, finds local center peaks and uses predicted displacements to separate touching objects. Boxes enclose the resulting masks. For field leaves, the decoder combines both leaf channels and restricts each component to one predicted parent. The association uses plant IDs alone. The hierarchical panoptic view then inherits the parent’s class. Class-agnostic grouping still depends on the original plant predictions.

## Choosing the decoder settings

We compared 18 settings per model on validation images only. The [selection script](select.cjs) crosses three pixel probability thresholds with six grouping configurations. We chose the highest arithmetic mean of pooled box F1, pooled mask F1 and foreground mean IoU, keeping the first setting in a tie. The [field trials](field-selection.json) selected a probability threshold of 0.55 and a minimum area of 14 pixels. The [SoyCotton trials](soy-selection.json) selected 0.64 and 60 pixels. These cutoffs apply to predictions. We retained small reference objects in the evaluation.

The separate field leaf decoder uses fixed settings, including a combined leaf probability threshold of 0.35 and a minimum area of 12 pixels. The field dataset lacks the leaf masks needed to optimize those settings.

## Validation and test results

The tables report percentages except for counts and count MAE, which measures objects per image. The [WeedsGalore](SOURCES.md#weedsgalore) rows measure plants. The [SoyCotton](SOURCES.md#soycotton-v3) rows measure leaves. The links open the full reports, including per-image counts.

| Dataset and split | Images | Mean IoU | Foreground mean IoU | Box F1 | Mask F1 | Mask PQ | Count MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| [WeedsGalore validation](field-val.json) | 26 | 77.41 | 67.27 | 59.76 | 57.07 | 39.16 | 17.42 |
| [WeedsGalore test](field-test.json) | 26 | 78.47 | 68.74 | 53.72 | 49.69 | 33.24 | 22.46 |
| [SoyCotton validation](soy-val.json) | 80 | 84.37 | 77.60 | 53.84 | 55.29 | 44.40 | 5.41 |
| [SoyCotton test](soy-test.json) | 80 | 79.79 | 70.90 | 47.44 | 48.74 | 39.02 | 8.28 |

### Test results by class

| Object | Reference | Predicted | Mask matches | Mask precision | Mask recall | Mask F1 | Box F1 | Count MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Maize plant | 256 | 306 | 209 | 68.30 | 81.64 | 74.38 | 73.67 | 3.15 |
| Weed plant | 1,712 | 1,646 | 765 | 46.48 | 44.68 | 45.56 | 50.39 | 20.46 |
| Soybean leaf | 1,128 | 699 | 378 | 54.08 | 33.51 | 41.38 | 40.61 | 8.04 |
| Cotton leaf | 733 | 682 | 412 | 60.41 | 56.21 | 58.23 | 56.25 | 3.79 |

**A close total can hide missed plants.** Across 26 field images the model predicted 1,952 plants against 1,968 references, yet the absolute error averaged 22.46 plants per image. It recovered a larger fraction of maize masks than weed masks. In the separate leaf study, soybean leaves accounted for 429 of the 480 leaves missing from the aggregate count.

**Tiny weeds.** In an exploratory breakdown of the field test results, 554 of 1,321 weeds with a reference box shorter than 30 pixels on its longer side matched a predicted mask (41.94%). For larger weeds, 211 of 391 matched (53.96%). We grouped reference IDs after matching all sizes together, using the [evaluator’s](evaluate.cjs) mask matches and the visible mask extents at 600 × 600. This comparison describes one image scale and dataset. It cannot establish performance relative to the full v1.1 detector.

**Leaf links.** In the [qualitative check](field-test.json), predicted leaves covered 46 of 47 points. Only 29 points also linked to the correct matched plant. Of 53 within-plant point pairs, 49 received distinct leaf IDs and 25 received distinct IDs with both leaves attached to the correct plant. The [sampling limits](#how-to-interpret-the-measurements) preclude an accuracy estimate for the hierarchy.

## Reproduce the study

Run the following commands from the repository root in an isolated Python environment. The reference environment used Python 3.12, NumPy 1.26.4, OpenCV 4.11.0, PyTorch 2.8.0 with CUDA 12.8 and Node.js 24. Preparing arrays and scoring the released weights need no GPU. Retraining uses an NVIDIA GPU and loads each training array into GPU memory.

Save the original [WeedsGalore ZIP](https://doidata.gfz.de/weedsgalore_e_celikkan_2024/weedsgalore-dataset.zip) as `run/weedsgalore-dataset.zip` and the [SoyCotton v3 ZIP](https://ndownloader.figshare.com/files/52692680) as `run/soy/SoyCotton.zip`. Create those directories first. Keep both archives intact for the checksum checks.

```sh
python -m pip install numpy==1.26.4 opencv-python==4.11.0.86
python seven/prepare.py run/weedsgalore-dataset.zip run/field
python seven/soy.py run/soy
node seven/evaluate.cjs --self-test
node seven/select.cjs field run/field seven run/field-selection.json
node seven/select.cjs soy run/soy seven run/soy-selection.json
node seven/evaluate.cjs field val run/field seven run/field-val.json
node seven/evaluate.cjs soy val run/soy seven run/soy-val.json
node seven/evaluate.cjs field test run/field seven run/field-test.json
node seven/evaluate.cjs soy test run/soy seven run/soy-test.json
```

To refit the networks, prepare the arrays above, then run the following commands. Use a fresh output directory for each experiment because the training scripts replace checkpoints and curves. GPU results may vary across runs.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python seven/targets.py run/soy
python seven/train.py run/field field
python seven/train.py run/soy soy
python seven/adapt.py run/field run/soy run/blade
python seven/train.py run/blade blade run/soy/model.pt
python -c "from pathlib import Path; import shutil; d=Path('run/models'); d.mkdir(exist_ok=True); [shutil.copyfile(Path('run')/k/(k+'.f16'), d/(k+'.f16')) for k in ('field','soy','blade')]"
```

For the new models, replace the model directory argument `seven` with `run/models` in the four scoring commands and use new output names. Set any experimental thresholds on validation photos before inspecting test results.

## How to interpret the measurements

- **Semantic intersection over union (IoU)** pools pixels across photos. Each class receives its intersection divided by its union. Mean IoU averages classes equally. Foreground mean IoU excludes background.
- **Instance masks and boxes** are evaluated separately. For each photo, the [evaluator](evaluate.cjs) ranks same-class pairs by decreasing IoU and accepts a pair at IoU ≥ 0.50 if neither object has a match. Ties use ascending reference ID, then prediction ID. We omit reference ID 255 pixels from both instance maps while retaining known semantic labels. Every remaining nonempty reference counts, including tiny objects.
- **Precision** measures the fraction of predictions matched. **Recall** measures the fraction of references recovered. **F1** is their harmonic mean. The pooled foreground scores combine counts across classes. They describe a single operating point.
- **Mask panoptic quality (PQ)** equals twice the sum of matched mask IoUs divided by the combined number of predictions and references. The pooled value weights classes by object counts and excludes background. The analogous box score uses box IoU. Neither measures the accuracy of the leaf hierarchy.
- **Count MAE** averages the absolute difference between predicted and reference counts over photos. Errors in opposite directions can cancel in the total count, so inspect per-class errors too.

**Evidence for leaf links is limited.** An AI assistant selected [47 points](landmarks.json) on apparent leaves of 12 maize plants and three weeds in five June 6 test photos without viewing predictions. The supplied masks confirm the plant ID and class around each point. For each point, we checked whether a predicted leaf covered it and whether that leaf belonged to the prediction matched to the reference plant. Within each plant, we also checked whether points on different apparent leaves received distinct leaf IDs.

The sample favors clear plants and lacks independent leaf outlines. It cannot establish field leaf accuracy. SoyCotton performance applies only to its own leaf task. Images taken at different heights, growth stages or sites may produce different results.
