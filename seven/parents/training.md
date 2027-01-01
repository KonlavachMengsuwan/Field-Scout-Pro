# Parent plant segmentation protocol

[Field results](README.md) · [Data attribution](../SOURCES.md) · [Validation record](validation.json) · [Locked configurations](selection.json) · [Checksums](SHA256SUMS.json)

## Data and objectives

We asked whether plant masks that retain more visible blade tissue improve automatic segmentation at crossings. We held the [Layered leaf network](../overlap/training.md), its 88-pixel scale setting, two orientations and the [B junction estimator](../stem/training.md) fixed. Each predicted leaf remains confined to its predicted plant. No user box or reference plant location entered field inference.

All three fits used RGB and reference plant masks from [WeedsGalore](../SOURCES.md#weedsgalore) (Celikkan et al., 2025, CC BY 4.0). We used the original spatial partition of 104 training, 26 validation and 26 test tiles at 600 × 600 pixels. We grouped weeds into one class and retained maize and background separately. Instance ID 255 was ignored for plant matching. Training began from project checkpoints learned on WeedsGalore. The unchanged leaf model also inherited openly licensed SoyCotton and PS-Plant supervision. No outside pretrained parameters were imported.

We used the existing [AI-assisted field panels](../crowd/training.md#leaf-annotations-and-paired-crops) to evaluate leaf recovery, including 53 overlapping blades among 271 validation marks. Test panels contained 476 marks on 112 distinct plants. Overlap was a visual judgment from visible tissue. Hidden leaf area was outside the target.

## Three fits

All fits updated the full [six-level U-Net](../train.py) with 388,551 trainable parameters. We used fused AdamW with weight decay 0.005, a one-cycle schedule with a 10% rising phase and no momentum cycling, gradient norm clipping at 3 and CUDA mixed precision with initial loss scale 512. We shuffled without replacement each epoch and retained the last batch. We exported the final weights in binary16 after folding batch normalization. The table gives scheduled updates and average training loss by epoch. The objectives differ across fits, so the loss values cannot rank the models.

| Model | Initial weights | Seed | Batch | Epochs × batches | Peak rate | First → last epoch |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Context](context/parent.f16) | B | 10832 | 16 | 96 × 7 | 0.00088 | [0.9410 → 0.8642](context/loss.csv) |
| [Contact](contact/parent.f16) | B | 10832 | 16 | 96 × 7 | 0.00088 | [1.3315 → 1.1604](contact/loss.csv) |
| [Recovery](recovery/mask.f16) | Repair | 10855 | 24 | 10 × 183 | 0.00080 | [0.5797 → 0.5401](recovery/loss.csv) |

**Context.** We continued training [B](../association/methods.md#training) using 320 × 320 crops. Three batches per epoch used the existing sampler with flips and transposition. Four used rotation over a full circle, random reflection and 0.80–1.30 source pixels per output pixel. We sampled RGB bilinearly and targets by nearest neighbor, correcting centroid offsets for subpixel sampling, rotation, reflection and scale. The [training code](fit.py) applies gamma, brightness, channel and noise perturbations. The baseline loss includes weighted class cross-entropy (background 0.45, maize 1.0, weed 1.35), Dice, center, displacement and boundary terms plus the B vote and pair penalties with coefficients 1.10 and 0.50.

**Contact.** We used the same initialization, sampler and schedule. We defined contact on the source image as valid plant tissue within five pixels in Chebyshev distance of another valid plant ID. We added 0.28 times mean class cross-entropy at contacts and 0.85 times a weighted smooth L1 loss on centroid displacements divided by 64 (transition 0.06). Weights were proportional to the inverse square root of the within-crop plant area, floored at 64 pixels before taking the square root. Contact pixels received six times the weight of other plant pixels.

**Recovery.** We continued training [Repair](../crowd/training.md#plant-proposals-and-repair-targets) from 4,376 proposals produced by one pass of B on training images. For proposals of at least 90 pixels, the largest shared area with a valid reference had to cover at least 28% of the proposal and 15% of the reference. We rescaled the longer bounding-box side to 64 pixels, sampled a 160 × 160 neighborhood and produced augmented 128 × 128 crops. In addition to color, geometric and mask perturbations, we randomly removed one side of the proposal (25%) or included nearby plant tissue on that side (25%). The cut direction was random and its offset from the center was 1–23 pixels. The target stayed fixed. The [model input](recovery.py) encodes the proposal in the blue channel. The [loss](../detail/boxfit.py) sums weighted class cross-entropy, foreground Dice loss and binary neighbor and edge losses with coefficients 0.16 and 0.13.

## Inference and selection

We averaged four rotations of each field network. For ensembles, we then averaged corresponding raw output maps equally. The existing [broadJoin decoder](../association/infer.js) formed proposals. Up to 64 of the largest proposals of at least 90 pixels received one correction pass, using an 80-pixel span for Repair or 64 for Recovery. We used an acceptance threshold of 0.72 with a 0.06 bonus for the previous owner. [Implementation](infer.js) · [Mask competition](../crowd/infer.js)

The optional second grouping pass processes masks in descending area. Each pixel votes for a center with the learned displacement, clipped at ±120 pixels per axis. Votes near predicted edges receive less weight. A mask can join a larger or equal-sized anchor of the same class if the distance between their weighted vote centers is below `m × min(32, 3 + 0.30√A)` and their geometric centroids are at most `12 + 2.1√A` apart. Here A is the anchor area in pixels. The smallest normalized vote distance wins. We recompute IDs, boxes, pixel counts and area-weighted scores. This pass preserves semantic labels and changes which pixels the subsequent leaf model sees together.

We [crossed](evaluate.cjs) five map sources (B, Context, Contact, B with Context, B with Contact), two correctors and four post-correction settings (off or maize/weed multipliers 2.25/1.00, 2.25/1.50 and 2.70/1.00). The [selection rule](select.cjs) used only validation. We computed the following weighted sum of fractions.

| Component | Weight |
| --- | ---: |
| Crossing blades with a correctly matched parent | 0.30 |
| Joint crossing matches | 0.20 |
| Mean fraction of each crossing blade inside its matched plant, zero for missing parents | 0.15 |
| Pooled plant mask PQ | 0.15 |
| Tiny weed plant recall | 0.10 |
| Joint matches among all marked blades | 0.10 |

We required at least the baseline counts of eligible and matched crossing blades. Maximum absolute losses relative to baseline were 0.005 for plant mask F1 and PQ, 0.01 for tiny weed recall, 0.015 for all blades and 0.02 for small weed blades. Twelve of 40 combinations passed. Ten also improved both parent eligibility and the weighted score. Plant groups ranked first among these ten. For each comparison family we kept its highest scoring admissible configuration, falling back to its highest score if none passed. Context and Contact alone failed the validation safeguards and remained scientific comparisons. We froze all six configurations for test evaluation. We chose to show Context and the ensemble as additional browser options after reviewing their test results.

| Validation configuration | Eligible / 53 | Crossing matches / 53 | All / 271 | Small weed / 115 | F1 (%) | Weighted score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Leaf boundaries | 32 | 13 | 187 | 98 | 63.15 | 0.4838 |
| Plant groups | 36 | 16 | 192 | 98 | 63.76 | 0.5306 |
| Plant context | 33 | 12 | 187 | 99 | 63.60 | 0.4881 |
| Contact with grouping | 31 | 14 | 187 | 101 | 62.48 | 0.4800 |
| Plant ensemble | 35 | 15 | 188 | 100 | 63.26 | 0.5211 |
| Recovery with grouping | 34 | 13 | 184 | 97 | 63.45 | 0.4982 |

## Evaluation

We [matched same-class plants](../evaluate.cjs) one to one by decreasing mask IoU at IoU ≥ 0.50. We then [matched leaves](../detail/bench.cjs) one to one at the same threshold within matched parents. A missing parent makes every marked blade on it a miss. On validation, leaf computation was restricted to predictions matched to annotated plants to save time. Test inference processed the full image with the browser limit of 320 plants. We computed plant F1 as twice the number of matches divided by the combined prediction and reference counts. PQ replaces the numerator count with the sum of matched IoUs. We calculated leaf F1 and PQ only for the complete subset, counting predicted leaves on the matched parents. For tiny weeds we measured the longer side of the reference bounding box on the 600-pixel grid and required a length below 30 pixels.

We [resampled](paired.py) 19 marked images for leaf and eligibility outcomes and 26 images for field outcomes, keeping all records of one photo together in both conditions. We used 10,000 paired draws with replacement (NumPy seed 8881), recomputed pooled ratios and used the 2.5th and 97.5th percentiles of finite differences. Only eight images contributed overlapping blades. The main entries in [intervals.json](intervals.json) compare Plant groups against Leaf boundaries. Nested `comparisons` entries compare the two exploratory browser modes against the same baseline. The key `selected` within each nested interval denotes the named comparator.

## Reproduction

Run from the repository root using the [Python, Node and data setup](../README.md#reproduce-the-study). Use a fresh `run` directory. The first two commands below verify the released reports and a synthetic 29/30-pixel boundary without a data download. The third prepares WeedsGalore from the [original archive](../SOURCES.md#weedsgalore).

```sh
node seven/parents/check.cjs
node seven/parents/geometry.cjs --self-test
python seven/prepare.py run/weedsgalore-dataset.zip run/field
```

**Score the released weights.** Copy the three fitted models into the evaluation directory. Skip this copy when refitting.

```sh
python -c "import shutil; [shutil.copytree('seven/parents/'+k,'run/parents/'+k) for k in ('context','contact','recovery')]"
```

**Alternatively, refit all three networks.** The training route requires CUDA. The commands below rebuild the upstream checkpoints before the new fits. If they already exist, resume at the appropriate step. Each fit writes a PyTorch checkpoint, training log and inference weights. GPU runs may vary. The proposal and evaluation scripts use the published B and Repair files to keep the reference pipeline fixed.

```sh
python seven/train.py run/field field
python seven/association/fit.py run/field run/parents/B B
python seven/detail/boxfit.py run/field run/parents/B/model.pt run/detail/box
node seven/crowd/proposals.cjs run/field run/crowd
python seven/crowd/refit.py run/field run/crowd run/detail/box/model.pt
python seven/parents/fit.py run/field run/parents/B/model.pt run/parents context
python seven/parents/fit.py run/field run/parents/B/model.pt run/parents contact
python seven/parents/recovery.py run/field run/crowd run/crowd/repair/model.pt run/parents
```

**Validate, freeze, then test.** Both routes use the following commands. The first line stages fixed assets from the earlier studies, including the earlier study’s selection file. The new validation choice is written separately under `run/parents`. The last argument of `run.py` controls the number of concurrent jobs.

```sh
python -c "import shutil; shutil.copytree('seven/stem/B','run/crowd/B',dirs_exist_ok=True); shutil.copytree('seven/crowd/repair','run/crowd/repair',dirs_exist_ok=True); shutil.copy('seven/crowd/selection.json','run/crowd/selection.json')"
python seven/crowd/prepare.py val run/field run/crowd
node seven/stem/maps.cjs val run/field run/crowd plants B
node seven/crowd/cache.cjs val run/field run/crowd 1
node seven/parents/maps.cjs val run/field run/parents
python seven/parents/run.py val run/field run/crowd run/parents 3
node seven/parents/select.cjs val run/parents
python seven/crowd/prepare.py test run/field run/crowd
node seven/stem/maps.cjs test run/field run/crowd plants B
node seven/crowd/cache.cjs test run/field run/crowd 1
node seven/parents/maps.cjs test run/field run/parents
python seven/parents/run.py test run/field run/crowd run/parents 3
node seven/parents/select.cjs test run/parents
python seven/parents/paired.py run/parents/results.json run/parents/intervals.json
```

**Check browser inference.** With the prepared test data, replay the published [worker](../worker.js) locally on RGBA inputs. The [replay check](replay.cjs) compares the field counts and each plant’s ordered leaf records with the released test results. It uses the repository’s published assets independently of refits.

```sh
node seven/parents/replay.cjs test run/field run/crowd overlap
node seven/parents/replay.cjs test run/field run/crowd parents
node seven/parents/replay.cjs test run/field run/crowd context
node seven/parents/replay.cjs test run/field run/crowd blend
```
