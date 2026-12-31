# Automatic leaf segmentation in crowded foliage

[Try Crowded leaves](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html#crowd) · [Training](training.md) · [Validation](validation.json) · [Test results](results.json) · [Uncertainty](intervals.json) · [Data credits](../SOURCES.md)

**Can an automatic plant outline help separate crossing leaves?** In our test images the new system matched 17 of 97 visibly overlapping blades, compared with 13 for [Leaf detail](../detail/README.md). All four additional matches in the pooled count came from the main panel. The two other panels showed no net gain on crossings. Most overlapping leaves still failed the joint plant and leaf test.

## Try it on a photograph

1. Open a close overhead photo of young maize and weeds, or select **Dense weeds**. Select **Crowded leaves** for this comparison. The [Leaf boundaries study](../overlap/README.md) describes the newer default. Analysis starts automatically and your photo stays on this device.
2. Select **Leaf instances**. **Inspect neighbors** visits up to ten areas where predicted plants lie close together. It changes the view only. A close pair can be two plants growing side by side.
3. Compare **Photo only** with the colored outlines. Select **Fit** for the whole scene. Switch to **Leaf detail** for the earlier automatic result or its optional box tool.

| Field photo | Leaf detail | Crowded leaves |
|---|---|---|
| ![Overhead photograph of dense weeds](photo.jpg) | ![Earlier automatic leaf outlines](earlier.jpg) | ![Automatic outlines after revising plant masks](automatic.jpg) |

**Figure 1.** The same area in three browser views of the Dense weeds example. Compare edges where the leaves meet. Colors distinguish predicted instances and can change between runs with different settings. The overlays illustrate the output and do not establish which boundaries are correct. Cropped RGB and browser overlays from [Celikkan et al., WeedsGalore validation tile `2023-06-15_0956`, CC BY 4.0](../SOURCES.md#weedsgalore).

## Materials and methods

### Study material

We retained the WeedsGalore spatial split of 104 training, 26 validation and 26 test images. The 600 × 600 RGB tiles show one maize field. The plant masks identify individual maize and weed plants. The leaf references are our own approximate, AI-assisted annotations. The fits used only [CC BY 4.0 data and project weights](../SOURCES.md). The earlier Focus weights also carry information from SoyCotton v3 through leaf network D.

We fitted **Repair** on 4,442 automatic plant proposals. For the two new leaf models, we added [128 visible blade outlines](train.json) to the earlier training set, giving 878 blades on 221 plants. **Clean** learned on reference plant crops. **Mixed** also received crops from automatic predictions. Both encountered simulated gaps in visible tissue. The [training protocol](training.md) gives checkpoint provenance, masks, loss terms, augmentation, schedules, seeds and logs.

AI assistants used enlarged RGB views and reference plant masks to mark additional [validation](val.json) and [test](test.json) plants without seeing predictions. A crossing meant apparent overlap or occlusion within a plant or by a neighbor. Touching edges alone were insufficient. The overlap analysis includes only explicit positive flags. Outlines cover visible regions. A disconnected tip or concealed fragment can be absent, and the order of occlusion is unknown. No expert verified these interpretations.

There were 89 validation plants with 271 marked blades in 21 images. The 35 newly marked plants provided 42 of the 53 crossing examples. One image supplied 22 of those 35 plants. Test plants came from the earlier main and challenge panels plus 14 distinct additional plants on five previously used June images. The additional panel targeted difficult cases and included 12 weeds and two maize plants. All its leaf inventories were partial. The panels share images but have distinct plant IDs within each image. Prior project studies had already used these test images. The comparison is exploratory.

### Automatic inference

The browser accepts a photo without a manual box, point or mask. The [worker](../worker.js) applies the existing B plant model in four orientations and groups predictions with `broadJoin`. The [new inference code](infer.js) then performs two steps.

1. **Revisit each plant boundary.** Repair considers the largest 64 plants with at least 90 analysis pixels each. The 128 × 128 crop maps the longer side of the predicted plant box to 80 pixels. The high bit of the blue channel carries the initial mask. A candidate at probability 0.50 must cover at least 42% of the original plant and share at least 35% of its own area with that plant. At each pixel the highest qualifying class probability wins, with a 0.06 bonus for the original owner and a threshold of 0.72. Unrevised neighbors retain their pixels. If a plant would fall below 32% of its original area, the algorithm restores its original partition and checks again. Plant IDs, counts, classes and original confidence scores persist. Areas, outlines and bounding boxes can change.
2. **Separate blades.** Mixed processes the largest 320 plants in 96 × 96 crops at 0° and 180°. After aligning the predictions it averages the outputs, removes points with foreground probability below 0.40 and groups pixels around predicted blade centers. The secondary peak threshold is 0.32, the suppression radius is eight crop pixels and the displacement multiplier is 0.94 with center refinement. The [existing junction model](../stem/README.md) estimates leaf connections. Each assigned pixel belongs to one blade under one plant. A completely missed plant cannot be recovered by this step.

### Model selection and scoring

The [mask comparison](masks.cjs) scored twelve combinations of minimum plant area (90 or 240 pixels), threshold (0.38, 0.55 or 0.72) and original-owner bonus (0.06 or 0.26) against an unchanged control. We rejected settings that reduced tiny weed recall or plant mask F1 by more than one percentage point. Ranking weighted parent intersection over union (IoU) for crossing blades by 0.45, parent IoU for all marked blades by 0.25, plant panoptic quality (PQ) by 0.20 and tiny weed recall by 0.10. Parent IoU counted once per marked blade, with zero for an unmatched plant. See the [mask scores](masks.json).

The [leaf comparison](study.cjs) evaluated 64 configurations across Focus, Clean and Mixed. We varied plant repair, one or two orientations, secondary peak threshold (0.32 or 0.48), and center refinement with displacement multiplier 0.82 or 0.94. Mixed also varied foreground trimming (off or 0.40). The two separately named controls repeat settings in this grid. We weighted match rates for crossings, all blades and small weed blades by 0.50, 0.25 and 0.15, respectively, and leaf PQ on complete plants by 0.10. We allowed declines of at most two percentage points for small blades and one for all blades. Selection required both more crossing matches and a higher score than Leaf detail. Ties favored fewer passes. The [chosen configuration](selection.json) was fixed before test scoring.

A match required a same-class [parent mask](../evaluate.cjs) at IoU ≥ 0.50 and a [leaf mask](../detail/bench.cjs) under that parent at IoU ≥ 0.50. We matched in descending IoU order, one to one, and counted unmatched parents as misses for their blades. During validation we saved computation by skipping leaf inference on plants outside the matched set after applying the size limit. Testing and browser use evaluated every plant within the limit. Neither used reference inputs for prediction.

Small weed blades had reference area below 150 pixels. Most plants had incomplete inventories, so percentages describe the fraction of marked blades matched. Additional predictions can include false splits. For plants judged visually complete we computed F1 as twice the matches divided by the sum of predicted and reference counts. PQ replaces the match count in that expression with the sum of matched IoUs.

## Results and discussion

**Table 1.** Validation and test matches for fixed alternatives. Each two-pass row used Repair and center refinement. Bold identifies the validation choice. The score is the weighted validation criterion above.

| Automatic system | Val. crossings / 53 | Score | Test crossings / 97 | Test all / 476 | Test small / 181 |
|---|---:|---:|---:|---:|---:|
| Leaf detail · one pass | 6 | 0.4043 | 13 | 216 | 87 |
| Repair + Focus · one pass | 8 | 0.4234 | 18 | 234 | 96 |
| Repair + Focus · two passes | 11 | 0.4553 | 19 | 235 | 96 |
| Repair + Clean · two passes | 9 | 0.4316 | 18 | 234 | 98 |
| **Repair + Mixed · two passes** | **12** | **0.4661** | **17** | **241** | **98** |

The earlier Focus network with Repair and two passes matched two more test crossings than Mixed. Mixed had the highest validation score and matched six more test blades overall than that alternative. We retained the validation choice to avoid selecting on test outcomes. Repair with unchanged one-pass Focus already accounted for much of the gain. This comparison provides little evidence that the new blade network alone improved separation at crossings.

**Table 2.** Paired test counts, Leaf detail → Crowded leaves. The categories overlap.

| Panel | Plants | Visible crossings | All marked blades | Small weed blades |
|---|---:|---:|---:|---:|
| Main | 69 | 2 → 6 / 30 | 155 → 173 / 288 | 78 → 87 / 130 |
| Earlier challenge | 29 | 5 → 5 / 39 | 43 → 48 / 122 | 9 → 10 / 32 |
| Additional plants | 14 | 6 → 6 / 28 | 18 → 20 / 66 | 0 → 1 / 19 |
| **Combined** | **112** | **13 → 17 / 97** | **216 → 241 / 476** | **87 → 98 / 181** |

Of the 97 crossing leaves, 55 initially had a matched parent and 66 did after repair. Joint matches increased from 2 to 3 of 18 for maize and from 11 to 14 of 79 for weeds. Across all 26 test images, plant mask F1 increased from 53.69% to 55.95%. For whole weed plants with a longer side below 30 pixels, mask matches increased from 566 to 590 of 1,321. These whole-plant measures use a different reference population from the blade counts.

On 25 plants judged visually complete, both systems predicted 83 leaves against 98 references. Matches fell from 60 to 59. Leaf F1 decreased from 66.3% to 65.2%, while PQ rose from 42.76% to 43.11%. On the [earlier connection panel](../stem/README.md), 75 and 83 of 142 marked blades, respectively, met both the matching and endpoint criteria. The junction weights stayed fixed.

**Table 3.** Changes in match rate in percentage points with 95% paired image bootstrap intervals. The [analysis](paired.py) resampled whole photos with replacement 10,000 times per panel group using seed 8881, pooling counts within each draw and excluding undefined rates. Earlier panels were combined before resampling to keep plants from a given photo together.

| Panel group | Metric | Change | 95% interval |
|---|---|---:|---:|
| Earlier panels | Crossings | +5.80 | −3.57 to +15.26 |
| Earlier panels | All blades | +5.61 | +0.29 to +10.29 |
| Earlier panels | Small weed blades | +6.17 | −1.94 to +13.58 |
| Additional plants | All blades | +3.03 | −4.29 to +11.84 |

Only eight earlier photos contributed crossings, yielding 9,999 valid draws. For additional plants the two methods matched equal numbers of crossings on every photo. Resampling therefore always returned zero change, which cannot establish equivalence. The [intervals](intervals.json) describe variation among these images and omit uncertainty from selecting the models, sketching leaves, and transferring to another site.

**Practical interpretation.** The overall match count increased, but 80 of 97 marked crossings still failed. Inspect the original image before relying on counts in dense foliage. The next useful test would use fully traced overlapping plants from independent fields, with separate scoring for plant assignment, missing blades and false splits.

## Reproduce the comparison

Use the [archive and environment instructions](../README.md#reproduce-the-study) and run from the repository root with Node.js 24, Python, NumPy and OpenCV. Allow approximately 2 GiB for inference caches in addition to the prepared data. These commands start in a clean run directory with the WeedsGalore ZIP. If `run/field` already exists, skip the first command. For newly fitted weights, follow the [training protocol](training.md) and copy only the B directory in the fourth command.

```sh
python seven/prepare.py run/weedsgalore-dataset.zip run/field
python seven/crowd/prepare.py val run/field run/crowd
python seven/crowd/prepare.py test run/field run/crowd
python -c "from pathlib import Path; import shutil; [shutil.copytree(Path('seven/crowd')/k, Path('run/crowd')/k) for k in ('repair','clean','mixed')]; shutil.copytree('seven/stem/B','run/crowd/B')"
node seven/stem/maps.cjs val run/field run/crowd plants B
node seven/crowd/cache.cjs val run/field run/crowd 1
node seven/crowd/masks.cjs val run/field run/crowd
node seven/crowd/study.cjs val run/field run/crowd
node seven/stem/maps.cjs test run/field run/crowd plants B
node seven/crowd/cache.cjs test run/field run/crowd 1
node seven/crowd/study.cjs test run/field run/crowd
python seven/crowd/paired.py run/crowd/results.json run/crowd/intervals.json
node seven/crowd/check.cjs
```

The run writes reports to `run/crowd`. The [last check](check.cjs) independently verifies the published files, configuration, model digests, example geometry and hierarchy. The [training logs](training.md#optimization-and-saved-runs) and frozen reports above provide reference values for comparison.
