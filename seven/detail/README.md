# Can we separate more leaves on small and crowded plants?

[Open the field tool](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html) · [Training and annotations](training.md) · [Results by plant](results.json) · [Source credits and terms](../SOURCES.md)

**Leaf detail matched 78 of 130 small weed leaves, up from 41 with Stem links.** The new model zooms in on each detected plant before separating its blades. This helped with small leaves. Automatic performance on visibly overlapping blades remained poor and varied between panels. A separate model lets the user isolate one crowded plant with a rectangle.

| Earlier leaf masks · Stem links | New leaf masks · Leaf detail |
|---|---|
| ![Earlier masks of weeds between maize blades](previous.jpg) | ![New plant-scale masks of the same leaves](focus.jpg) |

*Figure 1. Browser screenshots of the same area at 4× zoom with endpoint markers hidden. Colors separate predicted instances and can change between runs. Additional boundaries are visible near the middle of the image. Some may split a blade incorrectly. WeedsGalore validation tile `2023-06-06_0463` from Celikkan et al. (2025), RGB conversion, prediction overlays and viewport captures by Field Scout Pro, [CC BY 4.0](../SOURCES.md#weedsgalore).*

## Inspect a field photo

1. Open a close overhead photo of young maize and weeds, or try **Dense weeds**. Select **Leaf detail** to reproduce this study. The [automatic overlap comparison](../crowd/README.md) describes Crowded leaves. The [PS-Plant comparison](../overlap/README.md) describes the default mode. Choose **Leaf instances** and toggle **Show connections** to see the boundaries clearly.
2. Select a leaf and choose **Zoom to plant**. Follow **Show parent plant** or a numbered leaf button to inspect the group. Switch to **Stem links** for the earlier leaf masks.
3. For a crowded plant, select **Isolate plant** and drag a tight rectangle around its visible extent. Include its tips and as little neighboring foliage as possible. Choose **Redraw box** if the outline looks wrong. **Full photo** restores automatic analysis.

In assisted mode the overlay, counts and exports cover one plant. The JSON file records the user rectangle in `promptBox` and the pipeline name ends in `+box`. All measurements use the analysis grid, with at most 600 pixels on the longer side. Hidden tissue cannot be reconstructed from the visible masks. The soybean and cotton option retains its separate leaf models.

## Materials and methods

### Study population

We used the original WeedsGalore spatial partitions and the project’s open network checkpoints. The leaf model lineage also includes SoyCotton v3. The [training protocol](training.md) describes the two leaf fits and the separate model for user boxes.

The original field annotations identify plants. AI assistants examined RGB images and reference plant masks without viewing predictions. They added blade directions, separating cuts and polygons. We clipped the annotations to the source plant ID and checked that a blade’s interior and base marks lay on the corresponding mask. Labels are approximate and have no independent expert review. Earlier and supplemental records within a split have distinct tile and plant ID combinations.

| Panel | Tiles | Plants | Marked blades | Small weed blades | Marked crossings |
|---|---:|---:|---:|---:|---:|
| [Training](train.json) plus [earlier sketches](../stem/train.json) | 55 | 195 | 750 | 124 in the supplement | Unscored |
| [Validation](val.json) plus [earlier outlines](../stem/val.json) | 21 | 54 | 221 | 110 | 11 |
| [Main test](test.json) plus [earlier outlines](../stem/test.json) | 16 | 69 | 288 | 130 | 30 |
| [Additional test plants](challenge/test.json) | 9 | 29 | 122 | 32 | 39 |

A **small weed leaf** occupies fewer than 150 reference pixels after rasterization on the 600 × 600 grid. This area measure differs from the earlier tiny weed study’s whole-plant box length. An **overlap** flag denotes apparent crossing or occlusion involving another leaf, including a blade on another plant. Mere contact or convergence at a plant junction was insufficient. Only the supplemental panels contain overlap judgments. The small and overlapping groups may intersect.

The training supplement contains 124 small weed blades. The published validation and main test supplements add 121 and 146 visible blades, respectively. All 11 flagged validation blades were maize. The main test contains 17 flagged weed blades and 13 flagged maize blades. For the later challenge, we added 36 flagged weed blades and three flagged maize blades on previously unmarked plants. The samples favor recognizable shapes and cannot estimate field prevalence.

### Automatic models

We held the B plant detector, its [four-rotation grouping](../association/README.md) and the [junction estimator](../stem/README.md) fixed. Stem links used the earlier D leaf network on a full image. **Focus** and **Cross** started from D and learned on 96 × 96 views of individual plants. Cross added artificial occlusion and reduced image detail during training.

The [browser decoder](infer.js) preserves aspect ratio, maps the longer side of a predicted plant box to 76 pixels and darkens pixels outside the predicted plant. A model predicts blade centers, displacements, foreground and boundaries. The decoder takes local maxima and assigns each plant pixel to one center using its predicted displacement. It suppresses nearby peaks, removes very small regions and reassigns their pixels. With a qualifying center the decoder partitions the entire plant, so stems and uncertain regions may enter leaf masks. Foreground scores are descriptive. They do not represent calibrated probabilities of a correct instance.

To bound inference time, the tool processes up to the 320 largest plants. Additional plants keep their masks without leaf estimates. It skips a plant when the strongest candidate center scores below 0.15. An increase in the number of segments can reflect both recovered blades and false splits.

### Model selection and scoring

We compared 48 combinations on validation. Each network used one or two orientations, a secondary peak threshold of 0.32, 0.48 or 0.62, a minimum center separation of 8 or 12 crop pixels and one of two displacement rules. The first applied 82% of the predicted displacement. The second applied 94% and refined each center with votes weighted by foreground and boundary scores. The earlier model served as a fixed comparator.

The [selection score](bench.cjs) weighted the match rates for all marked blades (35%), small weed blades (25%) and flagged overlaps (20%), plus mask panoptic quality on visually complete inventories (20%). We chose these weights to emphasize small and overlapping leaves. The groups share observations. The score serves only to rank configurations. We [saved the best setting for each model and the overall choice](selection.json) before testing.

| Validation setting | All / 221 | Small / 110 | Overlap / 11 | Selection score |
|---|---:|---:|---:|---:|
| Stem links | 101 | 60 | 2 | 0.395 |
| **Focus, one pass** | **173** | 98 | 2 | **0.643** |
| Cross, two passes | 172 | **100** | 1 | 0.624 |

*Table 1. [Validation results](validation.json). The selected Focus configuration used a 0.32 secondary threshold, eight-pixel separation and the first displacement rule.*

A prediction had to match the reference plant of the same class at mask intersection over union (IoU) ≥ 0.50. We then matched leaves within that plant at mask IoU ≥ 0.50. Both steps assigned instances one to one in descending IoU order. Missing parents and missing blades counted as failures. We report the share of **marked blades matched**, since partial inventories cannot measure false positives across the whole field.

For plants judged to have complete visible inventories, we also counted all predicted leaves under their matched parent. F1 equals twice the number of matches divided by the combined number of predictions and references. Panoptic quality (PQ) uses twice the sum of matched IoUs over the same denominator. An unmatched reference plant contributes its marked leaves as misses. Predictions belonging to other plants fall outside this restricted assessment.

## Results and discussion

| Main test outcome | Stem links | Focus | Cross | Focus change in percentage points [95% interval] |
|---|---:|---:|---:|---:|
| All marked blades | 92/288 | **155/288** | 155/288 | +21.88 [16.89, 29.51] |
| Small weed blades | 41/130 | **78/130** | 76/130 | +28.46 [19.83, 41.75] |
| Apparent crossings | 3/30 | 2/30 | 3/30 | −3.33 [−18.76, 9.38] |
| Leaf F1 on complete inventories | 44.25% | 71.21% | 71.11% | +26.96 [15.82, 44.21] |
| Leaf PQ on complete inventories | 27.63% | 46.24% | 46.25% | +18.62 [11.63, 29.64] |
| Both attachment endpoints within tolerance | 45/142 | 75/142 | 75/142 | +21.13 [12.80, 30.00] |

*Table 2. [Paired image bootstrap](paired.py) with 10,000 resamples of the 16 annotated images, seed 8881. [Percentile intervals](intervals.json) compare Focus with Stem links using changes before rounding. Seven images contained flagged crossings. One resample had no crossings and was omitted for that outcome. Nine images contributed all 18 complete inventories, totaling 71 leaves on weeds. The last row uses only the [earlier endpoint panel and its original tolerance](../stem/README.md#evaluation-and-selection).*

**The clearest gain was on small weed leaves.** The match rate rose from 31.5% to 60.0%. Across all sizes, matches rose from 56 to 96 of 171 weed blades and from 36 to 59 of 117 maize blades. On the complete weed inventories, Focus matched 47 of 71 references with 61 predicted leaves. The earlier system matched 25 with 42 predictions. The model still missed or split many blades.

**Plant detection constrained the overlap results.** Only 16 of 30 marked crossings had a qualifying automatic parent match. In a separate [diagnostic run](test-diagnosis.json), supplying the exact reference masks increased overlap matches to 14/30 for the earlier decoder and 21/30 for Focus. This experiment isolates the role of plant boundaries. Those masks are unavailable during ordinary use.

**The earlier parent assignments remained stable.** Both automatic profiles recovered 229 of 277 marked leaf locations under the correct parent. Distinct leaf pairs under the correct plant rose from 251 to 281 of 346. Whole-plant tiny weed recall stayed at 566/1,321 across the 26 test tiles. The new leaf decoder can separate more blades without recovering a missed plant.

### Assisted analysis and additional plants

After the first automatic evaluation exposed errors at crossings, we trained a [box-guided model](training.md) on 5,061 training plants. It estimates the visible outline of one plant before Focus separates the leaves. We chose the box settings using validation plant IoU. For testing we simulated a box by independently perturbing the sides of each visible reference rectangle by up to 10% of its corresponding dimension. The model received the image and rectangle. A prompt supplies plant location and approximate scale, so this is an assisted task.

| Panel | Earlier automatic | Leaf detail automatic | Simulated box plus Leaf detail |
|---|---:|---:|---:|
| Main test, all leaves | 92/288 | 155/288 | 178/288 |
| Main test, small weed leaves | 41/130 | 78/130 | 97/130 |
| Main test, overlaps | 3/30 | 2/30 | 6/30 |
| Additional plants, all leaves | 23/122 | 43/122 | 56/122 |
| Additional plants, small weed leaves | 4/32 | 9/32 | 13/32 |
| Additional plants, overlaps | 3/39 | 5/39 | 10/39 |

*Table 3. [Main assisted results](box-test.json) and [additional plant results](challenge-results.json). The model matched 66/69 prompted plants in the main panel and 26/29 additional plants. Human-drawn boxes may produce different results.*

**Automatic overlap improvement remains uncertain.** The direction differed between panels. In the additional panel, six of nine images also appeared in the main panel, although the plants were different. Nineteen of 39 flagged crossings came from one image. The box tool recovered more marked crossings in both comparisons, but it still missed most. Single-field sampling, repeated dates, subjective outlines and incomplete coverage limit generalization. A useful next test would reserve another farm and evaluate independently traced crossed blades and actual user boxes.

## Reproduce the comparison

Use the [original environment and archive instructions](../README.md#reproduce-the-study). The scoring workflow uses Python, NumPy, OpenCV, Node.js and the WeedsGalore archive. Start with a fresh `run/` directory. For training, follow the [three fitting procedures](training.md). The commands below score the published weights without a GPU. Allow about 2 GiB for temporary prediction maps in addition to the prepared images.

```sh
python seven/prepare.py run/weedsgalore-dataset.zip run/field
python seven/detail/prepare.py val run/field run/detail
python seven/detail/prepare.py test run/field run/detail
python seven/detail/prepare.py hold run/field run/detail
python -c "from pathlib import Path; import shutil; [shutil.copytree(Path('seven/detail')/k, Path('run/detail')/k) for k in ('focus','cross','box')]; shutil.copytree('seven/stem/B','run/detail/B')"
node seven/stem/maps.cjs val run/field run/detail plants leaves B
node seven/detail/bench.cjs val run/field run/detail
node seven/stem/maps.cjs test run/field run/detail plants leaves B
node seven/detail/bench.cjs test run/field run/detail
python seven/detail/paired.py run/detail/results.json run/detail/intervals.json
node seven/detail/diagnose.cjs val run/field run/detail
node seven/detail/diagnose.cjs test run/field run/detail
node seven/detail/box.cjs val run/field run/detail
node seven/detail/box.cjs test run/field run/detail
node seven/detail/box.cjs test run/field run/detail hold
node seven/detail/check.cjs
```

The [offline checks](check.cjs) verify published settings, logs, network hashes, mask containment and result summaries. The [diagnostic script](diagnose.cjs) uses reference plant masks only for its separate comparison. The [box evaluator](box.cjs) uses simulated prompts only for the assisted runs.
