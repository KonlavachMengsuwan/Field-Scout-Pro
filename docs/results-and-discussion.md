# Results and Discussion

*Field Scout Pro v1.1 · Tiny weed detection, the v1.0 field study and the public browser analyzer*

The [seven-view browser results](../seven/README.md) report plant and leaf performance on different test sets. The original v1.1 tiny weed results below do not describe the new networks. [The paired leaf-to-plant comparison](../seven/association/README.md) reports results and image-level uncertainty for the updated seven-view browser application.

In the separate [leaf attachment experiment](../seven/stem/README.md#results-and-discussion), the learned estimator placed both endpoints within tolerance on 45 of 142 marked leaves, compared with 19 for the geometric baseline. The paired change was 18.31 percentage points (95% image bootstrap interval 10.32 to 27.50). Mean junction error declined in maize and increased in weeds. Both methods used identical masks, which yielded qualifying plant and blade matches for only 52 leaves. The 15 annotated images came from a single field and the estimated junctions lack independent anatomical verification.

In the [plant-scale leaf comparison](../seven/detail/README.md#results-and-discussion), automatic leaf matches increased from 92/288 to 155/288. For weed blades below 150 pixels in area, matches increased from 41/130 to 78/130 (change of 28.46 percentage points, paired image bootstrap interval 19.83 to 41.75). On visible crossings, automatic matches changed from 3/30 to 2/30 in the main panel and from 3/39 to 5/39 on additional plants. [Simulated boxes](../seven/detail/README.md#assisted-analysis-and-additional-plants) yielded 6/30 and 10/39. The direction of the automatic effect varied, and the assistance experiment used location information derived from reference masks.

In the [automatic overlap comparison](../seven/crowd/README.md#results-and-discussion), Crowded leaves matched 17/97 visibly overlapping blades and 241/476 marked blades overall. Leaf detail matched 13/97 and 216/476. The gain on overlapping blades arose entirely in the main panel. On earlier panels combined the change was 5.80 percentage points (95% paired image bootstrap interval −3.57 to 15.26). Both systems matched 6/28 on newly annotated plants in five previously used images. Small weed blade matches increased from 87/181 to 98/181 across panels, while F1 on 25 visually complete plants decreased from 66.3% to 65.2%. The validation choice had the most overall matches, although a two-pass variant using the earlier Focus weights with automatic plant correction matched 19/97 crossings. The new results support continued visual inspection in dense foliage.

In the [PS-Plant transfer study](../seven/overlap/README.md#results-and-discussion), the validation-selected model matched 22/97 crossing blades (22.7%) compared with 17/97 (17.5%) under Crowded leaves. Five additional leaves matched across three images, with no losses on that subset. The change was 5.15 percentage points (95% paired image bootstrap interval 0.00 to 16.00). The previous model with larger input crops alone reached 21/97. Layered at its original scale reached 23/97 on test images but only 9/53 on validation, compared with 13/53 for the selected settings. Overall matches rose from 241/476 to 248/476, including a change from 98/181 to 101/181 on small weed blades. These estimates apply to the existing single-field panels. [Separate indoor results](../seven/overlap/README.md#separate-check-on-ps-plant) used a supplied plant outline and cannot estimate automatic field performance.

In the [parent plant study](../seven/parents/README.md#results-and-discussion), the validation-selected grouping rule increased plant mask F1 from 55.95% to 56.40% and matched 253 of 476 blades, compared with 248 for Leaf boundaries. Both methods recovered the same 22 of 97 crossing blades. In exploratory comparisons, the ensemble recovered 28/97 (28.9%), a difference of 6.19 percentage points (paired 95% interval −4.65 to 10.83). It gained seven and lost one, with gains confined to two photographs. Small weed leaf matches fell from 101 to 99 of 181. Plant context achieved the highest plant mask F1 (56.94%) and recovered 613 of 1,321 tiny weeds, but it matched only 23 crossing blades. These findings suggest that retaining a blade within its assigned plant helps only when the leaf model can also distinguish its boundary. Repeated evaluation on one field and approximate annotations limit inference about other farms.

[v1.1 versus v1.0](#v11-compared-with-v10) · [Earlier field study](#field-detection-and-counts) · [Crop identification](#crop-identification) · [Potato overlap](#overlapping-potatoes) · [Earlier component tests](#earlier-component-tests) · [Browser models](#segmentation-and-cover-in-the-browser) · [Previous studies](#comparison-with-previous-studies) · [Discussion](#discussion) · [Reproduction](#evidence-and-reproduction)

On 224 test photographs, **v1.1 Standard produced 49 fewer unmatched tiny weed detections and found seven fewer labeled tiny weeds** than v1.0 Detail. Precision increased from 40.41% to 43.24%, while recall decreased from 60.42% to 58.80%. Mean absolute error in tiny weed counts fell from 1.804 to 1.554 weeds per photograph. The data support a reduction in counting error. They leave the change in recall uncertain.

These results describe the full field application. The public photo analyzer uses separately trained models to measure visible cover. Its [pixel results](#segmentation-and-cover-in-the-browser) answer a different question.

## Results

### v1.1 compared with v1.0

#### Selection on validation photographs

We compared five [candidate systems](materials-and-methods.md#v11-tiny-weed-study) on 204 validation photographs from 53 sessions. A tiny box measured less than 30 pixels on its longer side. Of 358 labeled tiny weeds, v1.0 found 182 and produced 382 unmatched tiny predictions. Only B and C increased the number of matches and reduced unmatched predictions while satisfying all safeguards. B found 185 with 362 unmatched predictions. C found 184 with 368 unmatched predictions. Their respective F<sub>1.25</sub> scores were 45.14% and 44.86%. We selected **B (YOLO11s-seg)** and fixed its review settings before testing.

E had the highest validation F1 among the five finalists (44.21%), with only 273 unmatched tiny predictions. It recovered 168 tiny references, 14 fewer than v1.0. The selection rule prioritized simultaneous improvement in both outcomes over a higher F1 alone.

#### Paired test results

The test set comprised 224 photographs from 58 other sessions, with 432 tiny weeds, 2,128 weeds of all sizes and 1,013 crops. We matched detections within each photograph at box intersection over union (IoU) ≥ 0.50. We counted a prediction as a false positive when it remained unmatched to an eligible reference in its category.

**Table 1A. Tiny weed detection on the primary test set.** Each candidate used its validation-selected settings. The retuned control used the original v1.0 weights with new thresholds. “Found” counts matched tiny references. False positives (FP) count unmatched tiny predictions. Mean absolute error (MAE) is in tiny weeds per photograph. [Full measurements](../data/v11/summary.json)

| System | Found / 432 | Recall | Precision | F1 | FP | MAE |
|---|---:|---:|---:|---:|---:|---:|
| v1.0 Detail | 261 | 60.42% | 40.41% | 48.43% | 435 | 1.804 |
| v1.0 retuned control | 261 | 60.42% | 40.92% | 48.79% | 426 | 1.772 |
| A · Retrained YOLO11n-seg | 239 | 55.32% | 43.38% | 48.63% | 342 | 1.455 |
| **B · YOLO11s-seg, v1.1 Standard** | **254** | **58.80%** | **43.24%** | **49.83%** | **386** | **1.554** |
| C · Additional P2 prediction level | 256 | 59.26% | 41.60% | 48.89% | 393 | 1.612 |
| D · C with hard negatives | 245 | 56.71% | 39.83% | 46.79% | 417 | 1.629 |
| E · D with patch verification | 231 | 53.47% | 45.86% | 49.38% | 301 | 1.339 |

None of the five finalists both increased tiny weed recall and reduced false positives relative to v1.0 on the test photographs. B had the highest tiny F1 among these finalists. E produced the fewest tiny false positives and the lowest tiny count MAE, but it missed 201 of 432 reference weeds in that size group. Retuning v1.0 alone removed nine unmatched predictions with no net change in matches.

**Table 1B. Paired changes for the selected release.** Changes are Standard minus v1.0 Detail, calculated before rounding. Rate differences are percentage points (pp). Count outcomes are per photograph. The 95% intervals use 5,000 paired, stratified recording-session resamples and are unadjusted for multiple outcomes.

| Outcome | v1.0 | v1.1 Standard | Change | 95% paired interval |
|---|---:|---:|---:|---:|
| Tiny weed recall | 60.42% | 58.80% | −1.62 pp | −4.26 to +1.66 |
| Tiny weed precision | 40.41% | 43.24% | +2.82 pp | +0.34 to +5.07 |
| Tiny weed F1 | 48.43% | 49.83% | +1.40 pp | −0.16 to +3.13 |
| Unmatched tiny detections | 1.942 | 1.723 | −0.219 | −0.453 to −0.005 |
| Tiny weed count MAE | 1.804 | 1.554 | −0.250 | −0.481 to −0.046 |
| All weed recall | 69.13% | 68.47% | −0.66 pp | −1.62 to +0.45 |
| All weed precision | 63.27% | 64.38% | +1.11 pp | −0.04 to +2.14 |
| All weed F1 | 66.07% | 66.36% | +0.30 pp | −0.43 to +1.24 |
| All weed count MAE | 2.808 | 2.594 | −0.214 | −0.401 to −0.042 |

![Standard versus v1.0. Tiny precision increased while unmatched predictions and count error decreased. Intervals for recall and F1 include zero.](../figures/v11-comparison.svg)

*Figure 1A. Changes in tiny weed detection and counting from v1.0 to v1.1 Standard. The intervals quantify variation across sampled sessions with the trained systems and settings held fixed. Positive changes favor detection rates and negative changes favor lower error counts.* [Paired counts](../data/v11/paired.csv) · [Analysis code](../analysis/v11.py)

Both versions matched 237 of the same tiny weeds. Standard gained 17 matches and lost 24. The number of photographs with at least one successful tiny match remained 74 of 93. Of 680 tiny predictions from Standard, 294 matched a weed of any size. In 231 pairs, both boxes were tiny. Another 23 tiny references matched larger predictions and 63 tiny predictions matched larger references. These boundary crossings explain why the numerator for recall (254) differs from that for precision (294).

The smallest labeled weeds remained difficult to locate. Among 56 references measuring 10–19 pixels, v1.0 matched 29 and Standard matched 28. Only 28 of Standard’s 136 predictions in that size band matched any weed. Among 376 references measuring 20–29 pixels, the versions matched 232 and 226, respectively. No reference weed measured less than 10 pixels. Of the 386 unmatched tiny predictions from Standard, 12 could be paired spatially with crop annotations, compared with 20 of 435 for v1.0. Overlap alone cannot establish that the detector confused a crop with a weed.

Absolute tiny count error decreased in 53 photographs, increased in 33 and remained unchanged in 138. Across all weed sizes, the corresponding counts were 55, 33 and 136. The five candidates preserved the v1.0 crop boxes in every primary test photograph. They matched 842 of 1,013 labeled crops from 962 predictions, with crop count MAE of 0.603. We did not reassess species identification, leaf segmentation or parent assignment in this comparison.

#### Alternative review settings

**Table 1C. Review settings for the same v1.1 detector.** We held the Weeds slider at 32%. The settings changed which proposals were retained during review. All three used the same 224 photographs. [Explore the comparison](https://konlavachmengsuwan.github.io/Field-Scout-Pro/#study)

| Setting | Found / 432 | Recall | Precision | F1 | FP | Tiny count MAE |
|---|---:|---:|---:|---:|---:|---:|
| Fewer alerts | 242 | 56.02% | 46.42% | 50.77% | 322 | 1.388 |
| Standard | 254 | 58.80% | 43.24% | 49.83% | 386 | 1.554 |
| Wider search | 271 | 62.73% | 39.70% | 48.63% | 480 | 1.902 |

Relative to Standard, Fewer alerts produced 64 fewer unmatched tiny boxes and found 12 fewer tiny weeds. Wider search found 17 more and produced 94 more unmatched boxes. Fewer alerts had the highest F1 of the three on this test panel. We retained Standard as the default chosen on validation photographs.

### Field detection and counts

The remaining field comparisons describe the earlier Multi-Crop and v1.0 Detail editions. In Tables 1–3 and Figures 1–2, **Detail** refers to v1.0. The additional potato photographs belong only to that earlier study.

The paired analysis included 224 CropAndWeed photographs from 58 recording sessions, with 2,128 labeled weeds and 1,013 labeled crops. We matched the final application outputs to reference boxes at intersection over union (IoU) ≥ 0.50. We calculated recall from labeled plants and precision from predictions. [Materials and Methods](materials-and-methods.md#paired-field-evaluation) describes the sampling, matching and session bootstrap.

**Table 1. Plant localization and counting at the default operating thresholds.** Changes are Detail minus Multi-Crop, calculated before rounding. Rate differences are in percentage points (pp). Mean absolute error (MAE) and signed error are in plants per photograph. Positive signed errors indicate overcounting.

| Outcome | Multi-Crop | Detail | Change | 95% paired interval |
|---|---:|---:|---:|---:|
| Tiny weed recall | 46.30% | 60.42% | +14.12 pp | +9.72 to +18.58 |
| Tiny weed precision | 39.30% | 40.41% | +1.11 pp | −2.45 to +4.02 |
| All weed recall | 64.57% | 69.13% | +4.56 pp | +3.26 to +6.08 |
| All weed precision | 63.49% | 63.27% | −0.22 pp | −1.86 to +1.16 |
| All weed F1 | 64.03% | 66.07% | +2.04 pp | +0.67 to +3.25 |
| Weed count MAE | 2.554 | 2.808 | +0.254 | −0.009 to +0.539 |
| Weed count signed error | +0.161 | +0.879 | +0.719 | +0.459 to +1.023 |
| Crop recall | 83.12% | 83.12% | 0.00 pp | 0.00 to 0.00 |
| Crop precision | 88.08% | 87.53% | −0.55 pp | −1.81 to 0.00 |
| Crop count MAE | 0.603 | 0.603 | 0.000 | −0.041 to +0.038 |

We resampled whole sessions in 5,000 paired draws. The intervals for weed F1, weed count MAE and signed weed count error are exploratory extensions of the [original interval analysis](../data/session_intervals.json), using the same draws. They are pointwise intervals without adjustment for multiple outcomes. F1 is the harmonic mean of precision and recall. The zero-width interval for crop recall arose because the two editions matched the same number of crops in every photograph. It describes the paired difference on these images, with no implication of perfect crop detection.

![Paired changes with 95% intervals. Tiny weed recall increased by 14.12 points. Precision and weed count MAE intervals cross zero.](../figures/paired-changes.svg)

*Figure 1. Paired changes in detection rates (A) and count MAE (B). The vertical line denotes no change. Positive changes indicate higher detection rates in A and larger errors in B. The two panels use different units.* [Plot code](../analysis/results_figures.py)

#### Where the additional detections occurred

Detail matched 1,471 weeds from 2,325 predictions, compared with 1,374 from 2,164. Tiny weeds accounted for 61 of the 97 net additional matches (62.9%). In that group, both editions found 191 weeds. Detail alone found 70 and Multi-Crop alone found nine. The remaining 162 were missed by both. Among 93 photographs containing at least one tiny reference weed, the number with a successful tiny match increased from 65 to 74.

![Weed recall and precision by longer box side. The two editions produced nearly identical recall above 79 pixels.](../figures/scale.svg)

*Figure 2. Weed localization by size. The four reference groups contained 432, 1,053, 369 and 274 weeds in increasing order of size. Recall uses the size of the reference box and precision uses the size of the prediction. Matching preceded size classification.* [Underlying counts](../data/weed_bands.csv)

The increase in recall extended to the 30–79 pixel group (677 to 714 matches). At 80–159 pixels the number decreased by one, and at 160 pixels or more it was unchanged. No reference weed measured less than ten pixels, so recall at that scale remains unknown. Pixel size alone cannot determine plant age or distance from the camera.

Of 730 tiny predictions from Detail, 295 matched a weed of any size. The remaining 435 had no match, compared with 363 of 598 tiny predictions for Multi-Crop. Only 232 of the Detail matches were tiny on both sides. Another 29 tiny references matched larger predictions, and 63 tiny predictions matched larger references. These boundary crossings explain why the numerator for tiny recall (261) differs from that for precision (295).

#### Count error within photographs

Across all weed sizes, the number of missed references fell from 754 to 657, while unmatched predictions rose from 790 to 854. The net excess of predictions over references consequently rose from 36 to 197. Absolute count error decreased on 32 photographs, increased on 60 and remained unchanged on 132. The interval for the mean change in absolute error included zero, whereas the signed error shifted toward overcounting (Table 1).

An exact count sometimes concealed incorrect locations. Detail returned the correct weed count on 51 photographs, yet missed at least one labeled weed on 19 of those photographs. An equal number of unmatched predictions offset the misses in each case.

### Crop identification

Both editions located 842 of 1,013 crops. Detail issued 962 crop names, six more than Multi-Crop. To evaluate identity, the archived scorer first matched all plants jointly, allowing a reference crop to be matched to a predicted weed. Of 1,013 reference crops, Detail left 104 unmatched and classified 67 as weeds. Among the 842 matched to named crop predictions, 826 received the correct first choice (**98.1%**). Those 826 correct names represented **81.5% of all reference crops** and **85.9% of all issued crop names**.

**Table 2. Identification by reference crop in the 224 primary photographs.** Reference totals and correct first choices were identical in both editions. The last column divides correct first choices by all references of the corresponding crop, including missed plants. The plant localization analysis matched crops separately. [Archived group totals](../data/component_results.json)

| Crop group | References | Located as crops | Correct first choice | Correctly located and named |
|---|---:|---:|---:|---:|
| Maize | 193 | 159 | 158 | 81.9% |
| Sugar beet | 233 | 198 | 194 | 83.3% |
| Pea | 20 | 17 | 17 | 85.0% |
| Pumpkin | 13 | 12 | 10 | 76.9% |
| Potato | 10 | 6 | 6 | 60.0% |
| Sunflower | 93 | 76 | 73 | 78.5% |
| Faba bean | 38 | 34 | 31 | 81.6% |
| Soybean | 413 | 340 | 337 | 81.6% |
| **Total** | **1,013** | **842** | **826** | **81.5%** |

Of the 187 reference crops without a correct name, 16 received an incorrect first choice. The other 171 arose before a crop name could be assigned to that reference. Soybean contributed 413 observations, while potato contributed only ten. The pooled percentage therefore reflects the crop composition of this panel.

### Overlapping potatoes

Across all crop groups in the primary panel, 297 plants in 50 photographs participated in at least one overlapping pair. Both editions located 227 of these plants (76.4%) and both members of 103 of 186 pairs (55.4%). We defined overlap by an intersection covering at least 10% of the smaller reference box.

The expanded panel of 231 photographs contained 19 potatoes in seven photographs from three sessions. The one additional correctly located potato came from a supplementary photograph. We counted all first-ranked potato suggestions, including those marked uncertain.

**Table 3. Potato outcomes by evaluation subset.** The subsets overlap. The seven positive photographs include all 19 potatoes. The two crowded photographs contain 13 potatoes, seven of which belong to qualifying pairs.

| Outcome and denominator | Multi-Crop | Detail |
|---|---:|---:|
| Potatoes located and correctly named, 7 positive photos | 12/19 | 13/19 |
| Potato count MAE, 7 positive photos | 1.00 | 0.43 |
| Potato count MAE, 2 crowded photos | 3.50 | 1.50 |
| Overlapping potatoes located, 10% criterion | 3/7 | 4/7 |
| Complete pairs located, 10% criterion | 0/4 | 1/4 |
| Overlapping potatoes located, 25% criterion | 2/5 | 2/5 |
| Complete pairs located, 25% criterion | 0/3 | 0/3 |
| Correct first choices / potato suggestions, all 231 photos | 12/16 (75.0%) | 13/23 (56.5%) |

The reduced count error had two distinct explanations. In [case 088](https://konlavachmengsuwan.github.io/Field-Scout-Pro/#evidence), Detail correctly identified one additional potato among five. In case 197, the number of potato suggestions increased from four to seven against eight labels, yet both editions matched only four potatoes. In this second case, all three extra suggestions were unmatched. Across the 224 photographs **without** potato labels, incorrect potato suggestions increased from four to seven. This negative subset differs from the 224-photo primary panel.

### Earlier component tests

The following measurements come from earlier stages of development. They describe individual capabilities under the recorded settings. The complete Detail application has a different plant detection pipeline, so its current performance on the seven field views cannot be inferred from these measurements alone.

**Table 4. Initial Pro evaluation on 772 PhenoBench validation tiles.** The initial application used plant and leaf thresholds of 0.40. Box matches required IoU ≥ 0.50 and mask matches required IoU > 0.50. F1 equals twice the matched count divided by the combined reference and prediction counts. [Component records](../data/component_results.json)

| Output | Reference instances | Predicted instances | Correct matches | F1 |
|---|---:|---:|---:|---:|
| Plant detection | 10,408 | 9,751 | 8,363 | 82.97% |
| Leaf detection | 35,503 | 30,081 | 26,617 | 81.17% |
| Class-aware plant masks | 10,408 | 9,751 | 8,293 | 82.28% |
| Leaf instance masks | 35,503 | 30,081 | 26,790 | 81.70% |
| Leaf and parent, class-aware | 35,503 | 30,081 | 26,335 | 80.31% |
| Leaf and parent, class-agnostic | 35,503 | 30,081 | 26,349 | 80.35% |

For semantic segmentation, the initial model achieved IoU of 94.82% for beet and 68.38% for weeds. Its pooled plant panoptic quality was 68.27%, calculated as the sum of IoUs of class-correct mask matches divided by the matched count plus half the unmatched prediction and reference counts. This pooling differs from averaging quality across classes. Under the class-aware hierarchy, 98.30% of matched leaf masks had the correct parent (26,335/26,790). Joint recovery of a leaf and its parent was 74.18% across all 35,503 reference leaves. The class-agnostic configuration allowed links to any plant. Its scorer required a matching parent mask regardless of plant class.

**Individual weed leaves.** At a score threshold of 0.48, the close-up model returned 269 leaf masks for 334 reference leaves on 36 held-out CropAndWeedAndLeaf plants. There were 224 one-to-one matches above mask IoU 0.50. Precision was 83.27%, recall 67.07% and F1 74.30%. Mean absolute count error was 2.75 leaves per plant.

**Weed names.** In the 12-species test on 309 individual plant images, the close-up classifier ranked the correct name first in 262 cases (84.8%) and among the first three in 306 (99.0%). This set included the same 36 plants used in the weed-leaf test and 273 field regions. The expanded identification test included those 273 regions among 731 annotated field regions. We applied both classification heads to the same regions with an 8% margin. The field classifier improved first-choice accuracy from 535/731 (73.2%) to 602/731 (82.4%) relative to the earlier classifier. For 420 eligible regions with a longer side of 30–159 pixels, the corresponding counts were 274 and 333. These tests supplied the plant location. They do not measure automatic identification of weeds below 30 pixels in full photographs.

### Segmentation and cover in the browser

The compact browser models were trained separately from the offline kit. We evaluated sugar beet on 771 PhenoBench validation tiles after excluding the illustrated example and maize on the 26 official WeedsGalore test images. The two datasets differ in camera geometry, plant density, acquisition dates and spatial resolution. We therefore interpret the results within each dataset.

**Table 5. Accuracy of the deployed WebAssembly models.** IoU, precision and recall pool pixels within each split. Cover MAE and signed error compare the percentage of each image occupied by a class against its annotated percentage. Positive signed error indicates excess predicted cover.

| Evaluation | Class | IoU | Precision | Recall | Cover MAE (pp) | Signed error (pp) |
|---|---|---:|---:|---:|---:|---:|
| PhenoBench | Sugar beet | 94.44% | 96.38% | 97.92% | 0.183 | +0.153 |
| PhenoBench | Weed | 64.78% | 78.81% | 78.44% | 0.096 | −0.002 |
| WeedsGalore | Maize | 58.32% | 63.78% | 87.21% | 0.749 | +0.732 |
| WeedsGalore | Weed | 65.65% | 77.13% | 81.51% | 0.730 | +0.302 |

The sugar beet model missed 230,412 weed pixels and assigned 225,494 non-weed pixels to the weed class. These errors nearly canceled in the pooled cover estimate. Their locations still mattered for the weed map. Of all labeled weed pixels, 11.72% were assigned to background and 9.84% to beet.

In maize, 53,333 weed pixels and 39,074 background pixels received maize labels. Together they accounted for 92,407 false-positive maize pixels, compared with 23,873 missed maize pixels. This imbalance explains the combination of high maize recall, lower precision and positive cover bias.

![Two confusion matrices with percentages within each labeled class and raw pixel counts. In maize, 10.73% of labeled weed pixels were assigned to maize.](../figures/pixel-errors.svg)

*Figure 3. Pixel classifications on the PhenoBench validation subset (A) and WeedsGalore test split (B). We pooled 202,113,024 and 9,360,000 pixels, respectively. Within each reference class, the diagonal gives recall and the other cells show how the remaining pixels were classified.* [Beet counts](../scout/beet-metrics.json) · [Maize counts](../scout/maize-metrics.json)

![Two real maize test images with their reference masks, browser predictions and pixel errors. The sparse scene contains missed weeds and the dense scene shows confusion along plant boundaries.](../figures/maize-errors.png)

*Figure 4. Examples of segmentation errors in maize. We ranked all 26 test images by the number of incorrectly classified pixels, including background, and selected ranks 13 (A) and 26 (B). In A, 2,547 of 3,798 errors were missed vegetation pixels. In B, 40,613 of 67,046 errors were background pixels labeled as vegetation and 24,055 were exchanges between maize and weeds. Light gray indicates agreement. The overall error fraction depends on the amount of background.* [Source images and labels by Celikkan et al.](https://github.com/GFZ/weedsgalore) · [Adaptations and credits](rights.md) · [Figure code](../analysis/maize_examples.py)

**Green cover.** The fixed color rule treated all vegetation as one class at the native 1,024 × 1,024 resolution. On the same 771 PhenoBench tiles, pooled vegetation IoU was 92.68% and the mean of per-image IoUs was 85.43%. From the first to the last acquisition date, mean labeled cover increased from 3.16% to 23.60% and pooled IoU increased from 85.87% to 95.60%. Images with larger foreground unions contributed more to the pooled estimate. Acquisition date, illumination and canopy development varied together, so these observations cannot isolate a growth-stage effect. [Date-specific measurements](../scout/green_cover.json)

## Comparison with previous studies

### Sugar beet on a common validation set

[Weyler et al. (2024)](https://arxiv.org/abs/2306.04557) released [validation predictions for ERFNet and DeepLabV3+](https://github.com/PRBonn/phenobench-baselines#predictions). We rescored those predictions on the same 771 tiles used to evaluate the public sugar beet model. For each model we treated partially visible plants as members of the corresponding crop or weed class. We sampled each baseline prediction and reference mask at the lower-right pixel of every 2 × 2 block to match the browser model's evaluation grid. The baseline outputs originally contained 1,024 × 1,024 pixels. The compact model processed 512 × 512 RGB inputs.

**Table 6. Reanalysis of PhenoBench validation predictions at 512 × 512 pixels.** The mean IoU is the unweighted average of the three class IoUs, including background. All scores in this table were calculated for this comparison. The original paper reports a [separate hidden-test evaluation](https://arxiv.org/pdf/2306.04557#page=6).

| Model | Background IoU | Beet IoU | Weed IoU | Mean IoU | Beet cover MAE (pp) | Weed cover MAE (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Field Scout Pro | 99.34% | 94.44% | 64.78% | 86.19% | 0.183 | 0.096 |
| ERFNet | 99.33% | 95.37% | 68.73% | 87.81% | 0.289 | 0.150 |
| DeepLabV3+ | 99.30% | 95.15% | 68.02% | 87.49% | 0.314 | 0.159 |

Relative to Field Scout Pro, weed IoU was 3.95 percentage points higher for ERFNet and 3.24 points higher for DeepLabV3+. Weed recall for those two models was 92.44% and 92.65%, respectively, compared with 78.44% for Field Scout Pro. Field Scout Pro achieved higher weed precision (78.81% versus 72.82% and 71.90%) and lower absolute error in weed cover. Missing fewer weeds at the pixel level and estimating total cover accurately thus favored different models.

In a second, exploratory comparison, we combined predicted beet and weed pixels into one vegetation class at native resolution. Vegetation IoU was 94.27% for ERFNet and 94.04% for DeepLabV3+, compared with 92.68% for the green rule. Mean absolute cover error was 0.436, 0.467 and 0.236 percentage points, respectively. The green rule cannot distinguish weeds from crops. The three systems were developed for different objectives, and these descriptive comparisons do not control for training or input resolution. [Reanalysis data](../data/phenobench-baselines.json) · [Scoring script](../analysis/rescore_phenobench.py)

### Maize on the published test split

We compared Field Scout Pro with the RGB rows of the three-class experiment in [Celikkan et al. (2025), Table 3](https://arxiv.org/pdf/2502.13103#page=6). We checked that the test identifiers matched the [authors' split files](https://github.com/GFZ/weedsgalore/tree/0ddf3a77bce282daf9d795de6f6c3d98e7fc9dcc/src/datasets/weedsgalore/splits). Both evaluations pooled the four weed categories into a single class. We excluded multispectral and six-class results.

**Table 7. WeedsGalore RGB test results on 26 images.** The first row comes from the deployed browser model. The two baseline rows give the authors' published metrics. We did not rerun their models.

| Model | Background IoU | Maize IoU | Weed IoU | Mean IoU |
|---|---:|---:|---:|---:|
| Field Scout Pro | 97.71% | 58.32% | 65.65% | 73.89% |
| DeepLabv3+ | 97.97% | 67.93% | 72.08% | 79.33% |
| MaskFormer | 97.73% | 70.18% | 69.85% | 79.26% |

The compact model's mean IoU was 5.44 percentage points below DeepLabv3+ and 5.37 points below MaskFormer. Its largest class-specific deficit was in maize, where the difference from MaskFormer was 11.86 points. The published models used pretrained ResNet-50 backbones. Field Scout Pro trained a 388,515-parameter network from scratch and used 8-bit RGB inputs. The comparison cannot separate the effects of pretraining, architecture, preprocessing and optimization. All 26 images came from one field.

## Discussion

### Interpreting the v1.1 tradeoff

The clearest change in Standard was a reduction in unmatched tiny boxes, from 435 to 386 (11.3%). Of the 50 fewer tiny predictions, 49 were accounted for by the net decrease in unmatched boxes and one by the decrease in matched predictions. Precision therefore rose even though the number of tiny references recovered fell. Both the recall and F1 intervals included zero. The data leave open the possibility of a small benefit or a loss in these rates across recording sessions.

The intended use determines which errors matter most. For a scout inspecting every alert, the 10–19 pixel predictions warrant particular scrutiny. Fewer alerts may reduce the number of boxes requiring inspection, whereas Wider search may help when missed plants are costly. No setting improved both tiny recall and the number of false positives relative to v1.0 on the test panel. We did not measure review time or the cost of a missed weed in the field.

The original detector benefited modestly from revised thresholds. This control shows that decision rules contributed to the results. Candidate B also differed from A in model size, initial weights, batch size and learning rate. D received extra training as well as added windows, and E had more settings available for selection. The data compare complete systems and do not isolate the causal effect of a larger model, a finer feature grid or a particular training example.

### When more detections help a scout

In the earlier comparison with Multi-Crop, v1.0 Detail increased the number of correctly located tiny weeds. A plausible explanation is that resizing a small window preserves more detail around a weed than resizing an entire photograph to a similar input width. The concentration of gains below 80 pixels is consistent with that mechanism. The earlier paired experiment changed two specialists and their decision rules together, so the contribution of any one component remains unresolved.

[Steininger et al. (2023), Table 3](https://doi.org/10.1109/WACV56688.2023.00372) also observed a size gradient on CropAndWeed. Their binary YOLOv5l6 model achieved average precision (AP) of 33.0%, 61.1% and 82.4% for small, medium and large instances. Their size bands used box area, and their AP integrated multiple confidence and IoU thresholds across crop and weed classes. Field Scout Pro used the longer side, a single operating point and an enriched image sample. The earlier evaluation also ignored detections overlapping unclassified vegetation. Our scorer retained predictions in unsupported regions. These differences preclude a direct ranking of the two systems.

For field inspection, the practical question is how much additional review the extra detections require. Detail produced 72 more unmatched tiny predictions for a net gain of 61 tiny reference matches. The two changes describe different size-defined groups, so their ratio would be misleading as a per-plant cost. Some unmatched predictions may correspond to vegetation outside the annotation vocabulary. A prospective trial could measure review time and the number of additional weeds confirmed on site.

### Why counts can conceal localization errors

Standard returned the exact all-weed count on 51 photographs, as did v1.0. Among those exact counts, at least one missed weed was offset by an unmatched prediction on 23 photographs for Standard and 19 for v1.0. A reduction in average counting error can therefore coexist with incorrect locations.

Only two primary photographs changed total crop count between Multi-Crop and v1.0 Detail. In case 197 the count rose from five to eight against eight reference crops, while only four crops matched in either edition. In case 032 the count rose from zero to three against zero references. The absolute errors changed by three in opposite directions, leaving the mean unchanged. These cases distinguish total crop counts from the potato suggestions discussed above.

[Mhango et al. (2021)](https://www.mdpi.com/2072-4292/13/14/2705) reported greater counting difficulty in dense potato stands with merged canopies. Their Faster R-CNN achieved a root mean squared error of 1.59 plants per subimage across 248 aerial test images. The present analysis used mean absolute error in first-ranked potato suggestions on seven positive photographs. Differences in error measure, image footprint and sample selection rule out a numerical performance ranking. The disappearance of the pair-recovery gain at the stricter overlap threshold further limits the evidence for improved separation of crowded potatoes.

### Leaf segmentation and transfer to new species

Correct parent assignment was common among matched beet leaves, but undetected leaves reduced joint recovery. Relaxing the parent class constraint changed the initial hierarchy F1 by only 0.04 percentage points. Neither observation establishes that a beet-trained field model can segment individual weed leaves under a mixed canopy.

[Martinko et al. (2026), Table 2](https://arxiv.org/abs/2605.03784) trained a leaf model on PhenoBench alone. Its mean average precision across mask IoU thresholds of 0.50–0.95 fell from 81.4% on their PhenoBench split to 35.4% on unseen CropAndWeedAndLeaf plants. Our weed-leaf model used CropAndWeedAndLeaf for fitting and evaluated a held-out subset at one operating point. The different exposure to the target dataset and different scoring rules make direct comparisons inappropriate.

### Implications and limits

The results support different uses for each output. For locating candidate weeds, review the additional boxes against the original photograph. For stand counts, inspect missed and duplicate plants even when the total looks plausible. For cover estimates, a small numerical error can coexist with a misplaced boundary. Localizing individual treatment targets would require further spatial validation.

The field sample favored weed-rich and overlapping scenes. Earlier development cycles used some of the same evaluation panels. The bootstrap represents variation among the sampled recording sessions with the trained models fixed. It cannot account for development choices, training variability or new farms. The benchmark comparisons likewise provide no estimate of performance with a different camera or crop variety.

A useful next experiment would reserve entire farms and acquisition dates before model selection, stratify images by plant size and canopy overlap, and evaluate the two specialists separately and together. Repeated training runs and blinded review of unmatched predictions would help distinguish model variability from incomplete annotations. Counting, localization, species identification and visible cover should remain separate outcomes.

## Evidence and reproduction

[Materials and Methods](materials-and-methods.md) · [Model specifications](model-specifications.md) · [v1.1 data guide](../data/v11/README.md) · [Earlier analyses](../analysis/README.md#results-and-discussion) · [v1.0 field data](../data/paired_counts.csv) · [Project overview](../README.md)

The [v1.1 public counts](../data/v11/paired.csv) support paired analyses after box matching. The [summary](../data/v11/summary.json) records the validation choices and test outcomes. The [v1.1 analysis script](../analysis/v11.py) recomputes the count-based estimates. Reconstructing which individual weeds changed match status requires the separate annotations and detections.

The [earlier aggregate records](../data/component_results.json) retain the separate evaluation stages and denominators. Repeating the original image-level field evaluation requires the separate kit. The browser comparison uses the [published model files and evaluation code](../scout/README.md#training-and-verification), original benchmark data and the authors' validation outputs. All earlier component scores refer to their respective development stages.

### References

1. Steininger, D., Trondl, A., Croonen, G., Simon, J., & Widhalm, V. (2023). [The CropAndWeed Dataset: A Multi-Modal Learning Approach for Efficient Crop and Weed Manipulation](https://doi.org/10.1109/WACV56688.2023.00372). *IEEE/CVF Winter Conference on Applications of Computer Vision*, 3729–3738.
2. Weyler, J., et al. (2024). [PhenoBench — A Large Dataset and Benchmarks for Semantic Image Interpretation in the Agricultural Domain](https://arxiv.org/abs/2306.04557). *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 46(12), 9583–9594.
3. Celikkan, E., Kunzmann, T., Yeskaliyev, Y., Itzerott, S., Klein, N., & Herold, M. (2025). [WeedsGalore: A Multispectral and Multitemporal UAV-based Dataset for Crop and Weed Segmentation in Agricultural Maize Fields](https://arxiv.org/abs/2502.13103). *IEEE/CVF Winter Conference on Applications of Computer Vision*.
4. Mhango, J. K., Harris, E. W., Green, R., & Monaghan, J. M. (2021). [Mapping Potato Plant Density Variation Using Aerial Imagery and Deep Learning Techniques for Precision Agriculture](https://doi.org/10.3390/rs13142705). *Remote Sensing*, 13(14), 2705.
5. Martinko, R., Steininger, D., Simon, J., Trondl, A., & Blaickner, M. (2026). [ReLeaf: Benchmarking Leaf Segmentation across Domains and Species](https://arxiv.org/abs/2605.03784). *CVPR Workshops*. [CropAndWeedAndLeaf dataset](https://zenodo.org/records/20116408).

[Return to Results](#results) · [Open the photo analyzer](https://konlavachmengsuwan.github.io/Field-Scout-Pro/analyze.html)
