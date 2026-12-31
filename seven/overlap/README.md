# Can leaf masks from indoor plants help in the field?

[Try Leaf boundaries](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html#overlap) · [Four training runs](training.md) · [Validation](validation.json) · [Field test](results.json) · [Paired uncertainty estimates](intervals.json) · [Source credits](../SOURCES.md)

**Leaf boundaries matched 22 of 97 visibly overlapping leaves (22.7%)** on the same field images where [Crowded leaves](../crowd/README.md) matched 17 (17.5%). The new system kept all 17 earlier successes. Five additional leaves matched across three photos. Most crossings remain unresolved.

The study also tested what happens when we simply enlarge the input to the earlier leaf model. That change alone yielded 21 matches. The evidence for a distinct contribution from the additional training is therefore limited.

## Inspect the same patch of foliage

Open **Dense weeds** or your own overhead maize photo. Choose **Leaf instances** and then **Inspect neighbors**. Use **Photo only** to check an edge. Change **Leaf matching** between **Leaf boundaries** and **Crowded leaves** to compare the two automatic results on the same photograph. A visit to nearby plants helps inspect possible errors. It cannot confirm that two leaves cross.

| Original image | Crowded leaves | Leaf boundaries |
|---|---|---|
| ![RGB image of overlapping field plants](../crowd/photo.jpg) | ![Automatic leaf outlines from Mixed](../crowd/automatic.jpg) | ![Automatic leaf outlines from Layered at the larger crop scale](boundaries.jpg) |

**Figure 1.** Aligned browser views of the Dense weeds example. Near the upper center, compare the boundaries of the smaller leaves beside the long, upright blade. Each color identifies a predicted instance within a view. Color changes between views have no biological meaning. This is a validation example, with no reference outlines displayed. Images are cropped browser adaptations of [WeedsGalore tile `2023-06-15_0956` by Celikkan et al., CC BY 4.0](../SOURCES.md#weedsgalore).

## Materials and methods

We added the University of Edinburgh’s [PS-Plant data](https://doi.org/10.7488/ds/2514) from Scorza, Bernotas and McCormick (2019). Its grayscale frames show *Arabidopsis thaliana* rosettes with manually traced individual leaves. We simulated field colors and combined 1,578 visible masks from 143 November frames with our earlier field training material. We withheld all 78 June frames for a separate experiment. PS-Plant, WeedsGalore and the inherited SoyCotton v3 data are available under [CC BY 4.0](../SOURCES.md).

We fine-tuned four models from Mixed. We compared continued field training, direct transfer from PS-Plant, extra supervision at leaf boundaries and simulated crossings. The last approach superimposes an individual Arabidopsis blade on a field crop during training and updates the visible leaf labels. The [training protocol](training.md) gives the data split, masking, objectives, optimizer, ablations and reproduction commands.

Plant detection, plant mask correction and the stem network stayed fixed. The model found the plants automatically in all field tests. We evaluated 80 configurations on 271 validation blades, including 53 marked crossings. We selected Layered with two orientations. For plants with at least 400 analysis pixels, the longer plant dimension spans 88 pixels in each 96 × 96 input crop, up from 76. Smaller plants retain the earlier scale. The [frozen settings](selection.json) passed the performance limits in the [validation comparison](validation.json). The follow-up search used earlier validation results to choose which variations to try.

We reused the [field evaluation panels](../crowd/README.md#study-material) and all their original references. A success required a correct plant class, a plant mask with intersection over union (IoU) of at least 0.50 and an individually matched blade under that plant with IoU of at least 0.50. Both matches were one to one. A missed plant counted as a miss for every marked blade on it.

The overlapping subset comprises blades judged to cross or obscure other leaves. Small weed blades cover fewer than 150 reference pixels. Both subsets contribute to the overall total. The field outlines and judgments are approximate AI-assisted references without expert review. Many plant inventories are incomplete, so the primary result is a **match rate among marked blades**. Extra predicted blades can be false splits.

## Results and discussion

**Table 1.** Automatic matches on distinct test plants. Counts are shown as Crowded leaves → Leaf boundaries. The three panels share photographs.

| Panel | Plants | Overlapping leaves | All marked leaves | Small weed leaves |
|---|---:|---:|---:|---:|
| Main | 69 | 6 → 8 / 30 | 173 → 176 / 288 | 87 → 88 / 130 |
| Challenge | 29 | 5 → 6 / 39 | 48 → 47 / 122 | 10 → 11 / 32 |
| Additional plants | 14 | 6 → 8 / 28 | 20 → 25 / 66 | 1 → 2 / 19 |
| **Combined** | **112** | **17 → 22 / 97** | **241 → 248 / 476** | **98 → 101 / 181** |

Of the 97 crossing leaves, only 66 had a matched plant. Of those, 44 still lacked a matching blade in the new system. The other 31 crossings could not pass the parent requirement. Performance increased from 3/18 to 5/18 on maize crossings and from 14/79 to 17/79 on weed crossings. Across all blades, the net gain of seven came from weeds. Maize remained at 86/165.

**Table 2.** Changes in percentage points, with 95% paired image bootstrap intervals. Gained and lost denote individual leaves matched by only one system.

| Outcome | Crowded leaves | Leaf boundaries | Gained | Lost | Change | 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Overlapping blades | 17.5% | 22.7% | 5 | 0 | +5.15 | 0.00 to +16.00 |
| All marked blades | 50.6% | 52.1% | 13 | 6 | +1.47 | −0.57 to +3.15 |
| Small weed blades | 54.1% | 55.8% | 5 | 2 | +1.66 | −1.16 to +3.66 |

The [paired analysis](paired.py) pooled counts across panels within each of the 19 photographs. We drew 10,000 samples of whole images with replacement using seed 8881. Only eight photos contained marked crossings. Three improved and five tied. One draw had no crossings and was excluded, leaving 9,999 defined changes for the percentile interval. The lower limit includes zero. A single field, repeated use of test panels across releases and subjective annotations limit generalization. These intervals omit uncertainty from the training runs and the validation search.

On 25 plants judged visually complete, matches increased from 59 to 60 of 98 leaves and predictions increased from 83 to 85. Leaf F1 rose from 65.19% to 65.57% and panoptic quality from 43.11% to 43.13%. On the [earlier connection panel](../stem/README.md), both models placed the two endpoints within tolerance for 83 of 142 marked blades. Among those 142, the number matching the plant and leaf masks alone fell from 95 to 93. The field-wide plant masks and counts were unchanged.

### How much did the new training contribute?

**Table 3.** Comparison of models and crop scales. Span gives the larger plant dimension inside a 96-pixel crop for plants with at least 400 pixels. All rows use two orientations, a 0.32 secondary peak cutoff, center refinement and no local smoothing.

| Model | Span | Validation crossings / 53 | Test crossings / 97 | Test all / 476 | Test small / 181 |
|---|---:|---:|---:|---:|---:|
| Mixed · previous default | 76 | 12 | 17 | 241 | 98 |
| Control · field only | 76 | 12 | 19 | 242 | 98 |
| Transfer · manual masks | 76 | 12 | 20 | 247 | 100 |
| Boundary · seam weighting | 76 | 12 | 20 | 245 | 101 |
| Layered · simulated crossings | 76 | 9 | 23 | 253 | 101 |
| Mixed | 88 | 11 | 21 | 244 | 99 |
| Control | 88 | 12 | 19 | 246 | 100 |
| **Layered · validation choice** | **88** | **13** | **22** | **248** | **101** |

At the original scale, adding PS-Plant directly to the matched training budget yielded one more crossing match than the field-only control. At the larger scale the selected model exceeded the original Mixed network by one and the continued-training control by three. Gains depend on the comparison and may reflect crop scale, sampling or training variability. The result cannot be attributed entirely to the new data.

Layered at span 76 produced the largest test count, 23/97, despite matching only 9/53 validation crossings. We retained the configuration chosen on validation. Switching after comparing test counts would use the same data for selection and evaluation.

### Separate check on PS-Plant

In the [June evaluation](rosettes.cjs), the supplied union of leaf masks defined a single plant per frame. We scored all 738 remaining leaf appearances at one-to-one mask IoU ≥ 0.50. This isolates leaf separation from plant detection. These images have no comparable crossing flags.

| Model | Matched / 738 | Predictions | Leaf F1 | Panoptic quality |
|---|---:|---:|---:|---:|
| Mixed · span 76 | 438 | 457 | 73.31% | 63.44% |
| Control · span 76 | 451 | 468 | 74.79% | 63.94% |
| Transfer · span 76 | 529 | 558 | 81.64% | 72.73% |
| Mixed · span 88 | 461 | 480 | 75.70% | 65.80% |
| Layered · span 88 | 549 | 589 | 82.74% | 73.84% |

These [conditional scores](rosettes.json) show stronger transfer within the controlled environment. Repeated images of the same plants are correlated. The supplied foreground, simulated color and indoor setting make the scores unsuitable as estimates of automatic field performance.

**Practical limit.** The app estimates visible tissue only. Check the original photograph before using leaf counts for dense plants. Future evaluation should include independently traced field images, multiple farms, repeated fits and explicit labels for false splits and concealed fragments.
