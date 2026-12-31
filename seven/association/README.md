# Which leaves belong to the same plant?

[Try the live comparison](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html) · [Methods and reproduction](methods.md) · [Weights, data and credits](../SOURCES.md)

The [Stem links study](../stem/README.md) adds projected leaf bases and plant junctions to the updated masks below. Select **Updated** to reproduce this earlier system without the endpoint overlay.

**The updated browser models linked 229 of 277 marked leaf locations to the correct plant. The original linked 135.** We tested both systems on the same images. A second check required two apparent leaves to receive separate IDs and the same correct parent.

Select **Leaf instances** and choose a leaf. **Show parent plant** opens the hierarchy with that plant selected. The numbered controls lead back to its leaves. Switch **Leaf matching** between **Updated** and **Original** to run either model on the same photo. Compare positions in the image because object numbers can change between runs.

## Strategies tested

| Question | Experiment | What it can address |
|---|---|---|
| Can each pixel point more accurately to its plant? | A increased the penalty for errors in the position of the plant center. | Parts of a long leaf can extend far from the stem. |
| Can the network separate touching plants? | B added extra weight near neighboring plants and compared pixel pairs. C trained with the same losses from scratch. | Adjacent leaves can be assigned to the same plant by mistake. |
| Does the viewing direction matter? | We compared one, two and four image orientations. | A leaf can point in any direction. Rotating a photo costs additional inference time. |
| Can separated pieces reconnect? | We compared seven grouping rules, including rejoining pieces that predict nearby centers. | Occlusions can split one plant into several visible fragments. |
| Can the model find more of the small leaves? | D learned from full-size and half-size leaf examples, plus a weak signal from plant masks. | A missing leaf cannot be assigned to its plant. |

## Validation and model choice

We evaluated 84 plant configurations with the original leaf network. We then held the chosen plant configuration fixed and evaluated a second leaf network. The selection rule combined point and pair results, plant mask F1 and a pixel overlap measure, with limits on losses in tiny weed recall and plant mask F1. See the [full protocol](methods.md), [plant selection](val.json) and [leaf selection](leaves.json).

| Validation configuration | Correct points / 131 | Correct pairs / 168 | Plant mask F1 |
|---|---:|---:|---:|
| Original | 74 | 80 | 57.1% |
| A with original grouping | 79 | 86 | 56.6% |
| B with original grouping | 73 | 75 | 57.5% |
| C with original grouping | 70 | 81 | 52.6% |
| B with four orientations | 76 | 88 | 60.8% |
| B with four orientations and fragment grouping | 84 | 93 | 61.8% |
| Original plants with D | 105 | 113 | 57.1% |
| Selected combination of B and D | 117 | 132 | 61.8% |

We selected [plant B](B/parent.f16) with four orientations, center voting and fragment grouping, together with [leaf D](D/leaves.f16). The selection was fixed before scoring the new test landmarks. The original option needs only one orientation. Both options use two networks in maize fields and process photographs on the device. The soybean and cotton leaf tool is unchanged.

## Paired test results

![Paired comparison of six test measures with 95% intervals. The corresponding values appear in the table.](comparison.svg)

| Outcome | Original | Updated | Change in percentage points [95% interval] |
|---|---:|---:|---:|
| Correct plant at a marked leaf | 135/277 (48.7%) | 229/277 (82.7%) | +33.9 [+21.9, +50.8] |
| Two distinct leaves on the correct plant | 119/346 (34.4%) | 251/346 (72.5%) | +38.2 [+30.9, +50.8] |
| Correct parent where both detected a leaf | 135/179 (75.4%) | 141/179 (78.8%) | +3.4 [−8.9, +16.6] |
| Linked pixel overlap | 36.6% | 50.6% | +14.0 [+8.7, +19.2] |
| Plant mask F1 | 49.7% | 53.7% | +4.0 [+2.2, +5.8] |
| Tiny weed mask recall | 41.9% | 42.8% | +0.9 [-0.4, +2.2] |

The first two rows cover 87 plants in 18 newly marked test images. The third uses the subset covered by both models. The final three rows use all 26 WeedsGalore test images. We used 10,000 paired resamples of whole images. Linked pixel overlap compares assigned leaf pixels with the matched reference **plant** mask. It cannot verify leaf contours. Scores and counts are available in the [per-image test file](test.json) and [paired analysis](paired.json).

### Did the assignment improve when both models found the leaf?

Both models covered **179** marked locations. In this common subset, the correct parent was assigned at **135/179 (75.4%)** with the original pipeline and **141/179 (78.8%)** with the update. The update corrected 21 assignments and lost 15 previously correct ones. Of 96 locations covered only by the update, 88 had the right parent. The original alone covered one more location and assigned it to the wrong plant. Both missed one location. This descriptive comparison separates detection from assignment, although a pair of overlapping predictions at the same point need not have identical outlines. [Coverage records](coverage.json)

| Plant class | Original correct points | Updated correct points | Original correct pairs | Updated correct pairs |
|---|---:|---:|---:|---:|
| Maize | 95/156 (60.9%) | 127/156 (81.4%) | 67/173 (38.7%) | 121/173 (69.9%) |
| Weeds | 40/121 (33.1%) | 102/121 (84.3%) | 52/173 (30.1%) | 130/173 (75.1%) |

On the separate set of 47 previously examined June points, the original linked 29 correctly and the update linked 35. Those points did not enter the new 277-point calculation. The published v1.1 detector study used a different pipeline and dataset.

### What changed in the field results?

| Test configuration | Correct points | Correct pairs | Mask F1 | Count MAE |
|---|---:|---:|---:|---:|
| Original | 135 | 119 | 49.7% | 22.46 |
| A | 127 | 112 | 49.1% | 26.27 |
| B | 129 | 108 | 49.7% | 26.42 |
| C | 132 | 113 | 48.5% | 23.77 |
| B with four orientations | 151 | 158 | 56.6% | 17.96 |
| B with fragment grouping | 140 | 130 | 49.1% | 27.73 |
| B with both changes | 141 | 139 | 53.7% | 22.38 |
| Original plus leaf D | 219 | 226 | 49.7% | 22.46 |
| Updated | 229 | 251 | 53.7% | 22.38 |

Each row uses the original leaf model unless D is specified. The updated pipeline uses D. Count MAE is the mean absolute difference between predicted and labeled plant counts per image. The updated model matched 566 of 1321 tiny weeds, compared with 554 previously. A tiny weed has a reference box shorter than 30 pixels along its longer side at 600 × 600 resolution.

**Most of the gain came from finding leaves.** The updated pipeline made 94 more correct links. Of those, 88 came from locations where only the update detected a leaf. The remaining six represent the net change at locations covered by both methods. On that common subset, the 3.4 percentage point difference had a [95% paired interval](common.json) from −8.9 to +16.6 points. The data leave the effect on reassignment alone uncertain.

Leaf model D paired with the original plant model recovered 219 correct points. Combining D with the selected plant configuration raised that figure to 229 and increased correct pairs from 226 to 251. Additional plant training alone did not consistently improve the results. Four orientations helped B on these images, while adding fragment grouping to the four passes reduced test performance with the original leaf model. We retained the configuration chosen on validation. A future study should compare D with and without fragment grouping on a new field.

Tiny weed recall and plant count error changed little. Both paired intervals include zero. Inspect individual plants before drawing conclusions from the total count.

## What to try next

1. **Check complete leaves.** Outline every visible leaf on a deliberately sampled set of openly licensed field photos and record its parent. Include ambiguous overlaps and mark uncertainty. Measure whole-leaf mask IoU and false splits alongside the point and pair checks.
2. **Trace leaf bases.** The [first comparison](../stem/README.md) covers visible bases and clear or inferred plant junctions. Next, measure performance specifically on crossing leaves and partially hidden plants.
3. **Test a second site.** Reserve a new openly licensed field with verified plant IDs and different lighting, crop spacing and growth stages. Keep the model locked before evaluation.
4. **Reduce browser processing time.** Train a single-pass model to reproduce the four-orientation predictions on training photos only. Retest both parent links and tiny weed recall before deploying it.

AI assistants selected the marked locations without viewing predictions. They favor conspicuous leaves and lack expert verification. The dataset labels whole plants. A predicted leaf can cover a marked point while missing part of the blade, including a stem or splitting another leaf. Repeated dates may include the same ground. These observations support an exploratory comparison within one field. They do not measure whole-leaf accuracy across farms.
