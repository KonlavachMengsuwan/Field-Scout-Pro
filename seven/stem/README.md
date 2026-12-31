# How accurately can we trace a leaf toward its stem?

[Try Stem links](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html) · [Annotations and training](training.md) · [Results by plant](results.json) · [Data credits and terms](../SOURCES.md)

The [Leaf detail release](../detail/README.md) retains the attachment estimator and changes the leaf masks. Select **Stem links** for the study described here.

An overhead photograph can show where a blade disappears under other foliage. It can also suggest where the leaves converge. We trained a network to estimate these two positions, the **visible leaf base** and the **projected plant junction**. The intervening stem may be hidden. A straight line between the estimates helps inspect the model’s interpretation of the photograph.

**Both endpoints were within tolerance for 45 of 142 marked leaves (31.7%)**, up from 19 (13.4%) with a geometric rule applied to the same masks. The largest gain was in maize. The network located weed junctions less precisely on average. Only 52 marked leaves had a matching leaf and plant mask, which limited the number of connections either method could recover.

![Maize and weed masks on an overhead validation image. Lines link blade interiors, estimated visible bases and projected junctions on four plants.](connections.png)

*Figure 1. Browser output for the maize row example. White dots mark blade interiors, coral dots indicate estimated visible bases and yellow diamonds mark shared junctions. Teal outlines denote maize, orange outlines denote weeds. The preview shows up to four large plants with leaves. WeedsGalore validation tile `2023-06-06_0463`, Celikkan et al. (2025), RGB conversion and model overlay by Field Scout Pro, [CC BY 4.0](../SOURCES.md#weedsgalore).*

## Inspect a connection

1. Open a close overhead photo of young maize and weeds, or try **Maize row**. Leave **Stem links** selected.
2. Select a plant in **Plants & leaves**. Use the numbered leaf buttons to follow one blade. From **Leaf instances**, use **Show parent plant** to see its neighbors.
3. Toggle **Show connections** to check the masks. Choose **Photo only** to see the underlying image. The **Updated** profile runs the same plant and leaf models without the attachment network. **Original** restores the first field models.

CSV and JSON include all predicted objects, regardless of which plant is highlighted. Coordinates are zero-based `[x,y]` on the analysis grid, measured from the upper left. The longer side is at most 600 pixels. Each plant has a `junction`. Each leaf has a `parent` ID, `interior`, `base`, `junction` and `gapPx`. The gap is the straight-line distance from base to junction in grid pixels. It cannot establish physical petiole length. Overlapping markers can coincide. The soybean and cotton mode has no plant identities or stem estimates.

## Study design

We extended the [plant and leaf study](../association/README.md) with **868 partial blade outlines and 251 plant junctions** across three spatial splits of one WeedsGalore field. The [training records](train.json) contain 626 outlines on 167 of 190 marked plants, including adaptations of earlier sketches. The other 23 plants supply junction supervision. We reserved [100 blades on 27 plants](val.json) for validation and [142 blades on 34 plants](test.json) for testing. The annotators worked without seeing predictions for the validation and test images.

We fine-tuned two copies of the project’s U-Net for 104 epochs. [Model B](B/stem.f16) started from a plant checkpoint and [model D](D/stem.f16) from a leaf checkpoint. Both learned base and junction offsets, a junction heatmap and auxiliary plant and blade masks. [Training details](training.md) describe the source archives, sketch construction, loss masks, transformations, optimization and logs. The endpoint models used the same field labels. The initial weights and random seeds differed.

### Baseline and learned estimates

We retained the released B plant masks with four rotations and fragment grouping, and the D leaf masks with a single pass. The previous tool predicted parent assignments only. We constructed a geometric comparator for this study by projecting each plant’s pixel centroid onto the nearest plant pixel and choosing the leaf pixel closest to that junction.

The [learned estimator](connect.js) converts each displacement into an endpoint vote. It pools votes over the corresponding predicted mask, weighting them by the foreground score, then reduces the influence of distant votes in a second pass. All output points lie on the appropriate predicted mask. The interior marker is the leaf pixel nearest its centroid.

- **Vectors** uses the pooled votes for both endpoints.
- **Peak** uses the base votes and chooses a junction from the learned heatmap, penalizing squared distance from the pooled junction vote.
- **Blend** combines the junction vote with the heatmap peak and moves the base estimate partway toward the junction before projection.

We tested each decoder with one pass or four quarter-turn orientations, giving 12 learned configurations. The [rotation code](predict.js) maps both vector pairs back into the original image axes before averaging.

### Evaluation and selection

We used [class-specific plant matching](../evaluate.cjs) at mask intersection over union (IoU) ≥ 0.50. We then required leaf mask IoU ≥ 0.50 under the matched parent. Both steps assigned instances one to one, in descending IoU order with ties resolved by reference then prediction order. We used the entire predicted leaf area in the leaf union. The sparse annotations support comparisons on the marked leaves only.

For each reference plant, tolerance was the larger of 3 pixels and 10% of the longer side of its visible bounding box. The **joint success rate** requires a matched plant, a matched leaf and both endpoint distances within this tolerance. Missing matches count as failures. We separately report mean Euclidean error for matched plants and matched leaves. A junction contributes once per matched plant to its mean error, and once per matched blade to joint success.

The [selection script](evaluate.cjs) divided each distance by its tolerance and capped the ratio at 3. It averaged the mean junction and mean base ratios with equal weight. Lower scores were preferable. We ranked the learned settings on validation only.

| Validation setting | Junction error (px) | Base error (px) | Joint successes / 100 | Score |
|---|---:|---:|---:|---:|
| Geometry | 6.64 | 4.36 | 28 | 0.829 |
| B, one pass, blend | 2.25 | 3.14 | 45 | 0.454 |
| **B, four passes, peak** | **2.22** | **3.11** | **48** | **0.447** |
| D, one pass, blend | 3.18 | 3.63 | 42 | 0.619 |
| D, four passes, peak | 2.23 | 3.16 | 43 | 0.455 |

*Table 1. Best decoder per starting checkpoint and pass count. All settings matched 27 plants and 51 blades. See [all validation scores](validation.json). The small difference between the two best scores provides limited evidence about the effect of initialization.*

We also tested whether similar junction votes justified combining additional same-class fragments. Strengths 0, 0.8, 1.3 and 1.8 yielded 48, 48, 48 and 47 joint successes. We required an increase with no decline in plant mask F1 or previous point and pair scores, and at most a one-percentage-point reduction in tiny weed recall. No extra merging qualified. We saved [B with four rotations, peak decoding and zero extra merging](selection.json) before scoring the test set.

## Results and discussion

| Test measure | Geometry | Stem links | Paired change [95% interval] |
|---|---:|---:|---:|
| Mean junction error, 29 matched plants | 9.20 px | 2.91 px | −6.29 [−9.16, −3.27] px |
| Mean base error, 52 matched leaves | 5.75 px | 4.64 px | −1.11 [−1.89, −0.03] px |
| Joint success, all 142 marked leaves | 19/142 | 45/142 | +18.31 [+10.32, +27.50] percentage points |

*Table 2. Changes are calculated before rounding. We drew 10,000 [paired bootstrap samples](paired.py) of the 15 annotated test images with replacement, keeping all observations from each sampled image together. The [percentile intervals](intervals.json) describe this selected panel. Repeated dates may cover the same ground, so the intervals can understate uncertainty across fields.*

| Test subset | Matched plants | Matched blades | Joint successes, geometry → learned | Mean junction error, geometry → learned |
|---|---:|---:|---:|---:|
| Maize | 18/22 | 29/93 | 6 → 28 | 13.49 → 2.41 px |
| Weeds | 11/12 | 23/49 | 13 → 17 | 2.18 → 3.74 px |
| Clear junction | 14/16 | 26/67 | 13 → 26 | 10.22 → 1.93 px |
| Inferred junction | 15/18 | 26/75 | 6 → 19 | 8.25 → 3.83 px |

*Table 3. Class and visibility are separate partitions of the same observations. The last two rows repeat the plants grouped by visibility.*

**The strongest improvement was in maize.** A long blade can pull a plant’s centroid away from the whorl. A model that uses local appearance and the direction of neighboring blades can compensate for this shift. This explanation remains a hypothesis. The average junction error increased on the 11 matched weeds, although more weed bases passed tolerance (19 versus 15) and four more weed leaves passed the joint criterion.

**Mask quality limits coverage.** Of 142 marked leaves, 90 lacked a qualifying leaf and plant match. Of the 52 matched leaves, 45 passed the joint criterion. Reporting 45/52 alone would conceal most failures. This release places landmarks on existing masks. The earlier parent check remained at 229/277 correct locations and 251/346 correct pairs. Across all 26 test tiles, plant mask F1 remained 53.7% and tiny weed recall remained 566/1,321. These checks address different questions from whole-blade matching.

**Scope and uncertainty.** AI assistants selected visible plants and prepared approximate outlines with image processing. No independent botanist verified the marks. Eighteen of 34 test junctions were inferred, and the tracing procedure varied across splits. The field’s test partition was used in earlier studies, so this is a new annotation task on familiar test imagery. These results cannot establish accuracy on another farm or reveal hidden anatomy. A useful next experiment would compare leaf segmentation models on fully outlined plants, especially crossed blades and small weeds, with a second field reserved for testing.

## Reproduce the comparison

From the repository root, follow the [environment instructions](../README.md#reproduce-the-study) and the [four data preparation commands](training.md#reproduce-the-fits). Scoring released weights uses the WeedsGalore archive, Python, NumPy, OpenCV and Node.js. The [maps script](maps.cjs) executes the browser weights in WebAssembly and writes temporary floating-point arrays. Allow about 2.5 GiB for these maps. Use an empty output directory for each study.

```sh
python -c "from pathlib import Path; import shutil; [shutil.copytree(Path('seven/stem')/k, Path('run/stem')/k) for k in 'BD']"
node seven/stem/maps.cjs val run/field run/stem
node seven/stem/evaluate.cjs val run/field run/stem
node seven/stem/maps.cjs test run/field run/stem plants leaves B
node seven/stem/evaluate.cjs test run/field run/stem
python seven/stem/paired.py run/stem/results.json run/stem/intervals.json
node seven/stem/check.cjs
```

For new fits, skip the copy command, follow the [training protocol](training.md) and substitute the checkpoint selected on validation for `B` in the test map command. The bootstrap script checks the released study’s fixed matches. The [offline checks](check.cjs) verify rotation, projection, the saved selection and worker behavior for the published weights.
