# How we compared leaf-to-plant links

[Study results](README.md) · [Original seven-view pipeline](../README.md) · [Data sources and credits](../SOURCES.md)

We asked whether the field model could separate leaves **and** assign them to the correct plant. We compared the same 600 × 600 RGB tiles across methods, preserving the WeedsGalore spatial split of 104 training, 26 validation and 26 test images. The crop class was maize. We combined the four weed categories.

## Reference data

WeedsGalore supplies plant masks and classes. AI assistants added one point per distinct apparent leaf on selected plants, using enlarged RGB images and reference masks without consulting predictions for placement. The [comparison script](compare.cjs) checks for duplicate plants and points within each image and verifies the reference plant and class throughout each point’s 3 × 3 neighborhood.

| Landmark sample | Images | Plants | Points | Pairs within plants |
|---|---:|---:|---:|---:|
| [Validation](validation.json) | 26 | 39 | 131 | 168 |
| [May test images](early.json) | 13 | 53 | 142 | 129 |
| [June test images](late.json) | 5 | 34 | 135 | 217 |
| [Earlier June check](../landmarks.json), reported separately | 5 | 15 | 47 | 53 |

The primary test analysis pools 277 points and 346 pairs on 87 plants in 18 newly marked images. The earlier check stays separate because its results were already known. Plant and pixel measurements use all 26 test images, including those evaluated in the original study. The landmarks favor distinguishable leaves and lack expert verification. Points on the same plant share visual information, and plants with more marks contribute more pairs.

## Training

All candidates use the [original U-Net and five loss terms](../train.py). We trained on 320 × 320 augmented crops with batches of up to 16, mixed precision, AdamW, weight decay 0.005, gradient norm clipping at 3 and a one-cycle schedule with a 10% rising phase. We exported the final epoch for browser inference.

| Candidate | Starting weights | Additional epochs | Peak learning rate | Seed |
|---|---|---:|---:|---:|
| [A](A/loss.csv) | Original field model | 96 | 0.00095 | 1817 |
| [B](B/loss.csv) | Original field model | 96 | 0.00095 | 1817 |
| [C](C/loss.csv) | Random initialization | 224 | 0.003 | 1819 |
| [D](D/loss.csv) | Original field leaf model | 20 | 0.00065 | 8731 |

**Plant models.** [A, B and C](fit.py) add a smooth L1 penalty on each plant pixel’s displacement toward its reference centroid, in units of 64 pixels. B and C give fourfold weight to pixels within five pixels of another plant in an 11 × 11 neighborhood. They also penalize differences in displacement errors between labeled pixels separated horizontally or vertically by 4, 8, 16 or 32 pixels. Cross-plant pairs receive fourfold weight. Both penalties use β = 0.06, with coefficients 1.10 for displacement and 0.50 for pairs. A and B share starting weights, schedule and seed. Sampling pairs consumes additional random draws, so their augmented batches can differ.

**Leaf model.** [D](leaves.py) trains for 500 updates. Each batch includes eight original-scale leaf windows, four mosaics of four half-scale windows each, and four field crops with plant masks only. The last four contribute a binary vegetation loss weighted fivefold on plant pixels and scaled by 0.55. They supply no individual leaf targets.

## Measurements

The [evaluator](../evaluate.cjs) matches same-class plants one to one by descending intersection over union (IoU) at IoU ≥ 0.50. It matches masks and boxes independently. Plant mask matches define parent identity. Reference ID 255 pixels are excluded from both instance maps. Unmatched reference plants remain in the denominators.

- **Point rate** is the fraction of all points covered by a leaf linked to the matched plant. Coverage alone credits any predicted leaf.
- **Pair rate** is the fraction of all unordered pairs on one reference plant that receive two distinct leaf IDs, both linked to its matched plant. A missing leaf fails the pair.
- **Pixel overlap** is `2C / (V + L)`. V counts reference plant pixels. L counts all pixels assigned to predicted leaves. C counts assigned pixels on the correct matched parent. This proxy measures plant coverage and ownership. It cannot verify leaf boundaries.
- **Plant F1** is twice the pooled match count divided by the combined reference and prediction count. Mask panoptic quality substitutes the sum of matched IoUs for the match count. Count MAE averages absolute count errors per tile.
- **Tiny weed recall** is the fraction of reference weeds with a mask match among those whose visible reference box measures less than 30 pixels on its longer side. We grouped weeds by size after matching all sizes together.

## Selection before testing

**Stage 1.** With the original leaf network fixed, we evaluated [84 validation configurations](val.json). We crossed four plant models (original, A, B and C) with one, two or four orientations and seven [grouping rules](infer.js). Inputs used 0°, then 180°, then both quarter turns. We transformed scores and displacement vectors back to the original coordinates before averaging. Grouping varied center detection, the influence of displacement votes and whether same-class fragments voting for nearby centers could rejoin.

We maximized `0.35 × point rate + 0.25 × pair rate + 0.20 × pixel overlap + 0.20 × plant mask F1`. Eligible configurations lost at most one percentage point of mask F1 and two points of tiny weed recall relative to the single-pass original. Ties favored fewer passes.

**Stage 2.** On the same [validation images](leaves.json), we compared D with the original leaf network under both the original and selected plant configurations. D could replace the original only if it increased the selected configuration’s objective without reducing either landmark rate. A separate baseline probe of leaf size cutoffs was exploratory. Both stages retained the [original field leaf thresholds](../decode.js), including a 12-pixel minimum area. We fixed the selected configuration before [testing](test.json). Additional test configurations help separate the effects of model, orientation and grouping choices.

**Uncertainty.** The [paired bootstrap](paired.py) resamples whole images with replacement, keeping both systems together. Each of 10,000 draws (seed 8881) recomputes pooled scores on 18 marked images for point and pair rates, or 26 images for other measures. We used the 2.5th and 97.5th percentiles of finite differences (selected minus original). These descriptive intervals may understate uncertainty across fields because acquisition dates can revisit the same sites.

**Coverage analysis.** After selection, we reran both released pipelines at all 277 new points. We separated locations where both covered a leaf from locations covered by only one. For the common subset, [we resampled](common.py) the 18 whole images 10,000 times with seed 8881 and recalculated both rates using the same denominator per draw. This exploratory comparison conditions on detection by both models. It describes a selected subset.

## Reproduction

From the repository root, follow the [environment and archive instructions](../README.md#reproduce-the-study). To score the released weights, prepare the field arrays and copy the four candidate files into a fresh output directory.

```sh
python seven/prepare.py run/weedsgalore-dataset.zip run/field
python -c "from pathlib import Path; import shutil; [shutil.copytree(Path('seven/association')/k, Path('run/parents')/k) for k in 'ABCD']"
```

Alternatively, refit the [original networks](../README.md#reproduce-the-study) through the blade training step, then train the candidates in a fresh directory.

```sh
python seven/association/fit.py run/field run/parents/A A
python seven/association/fit.py run/field run/parents/B B
python seven/association/fit.py run/field run/parents/C C
python seven/association/leaves.py run/field run/blade run/parents/D
```

For either route, `run/parents` should contain `A/parent.f16`, `B/parent.f16`, `C/parent.f16` and `D/leaves.f16`. Run these commands in order. The test command reads the validation selections. The comparison always loads the original `field.f16` and `blade.f16` from `seven/`. Refitting may vary across GPU environments.

```sh
node seven/association/compare.cjs val run/field run/parents
node seven/association/compare.cjs leaves run/field run/parents
node seven/association/compare.cjs test run/field run/parents
python seven/association/paired.py run/parents/test.json run/parents/paired.json
```

For the additional [coverage analysis](coverage.cjs), use the **published weights**. The first command checks the released files, selection, scores, baseline agreement and rotation handling without any archives.

```sh
node seven/association/check.cjs
node seven/association/coverage.cjs run/field run/parents/coverage.json
python seven/association/common.py run/parents/coverage.json run/parents/common.json
python seven/association/plot.py run/parents/paired.json run/parents/common.json run/parents/comparison.svg
```
