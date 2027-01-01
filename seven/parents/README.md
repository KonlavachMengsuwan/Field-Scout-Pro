# Separating leaves by improving the plant mask

[Plant groups](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html#parents) · [Plant ensemble](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html#blend) · [Plant context](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html#context) · [Previous release](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html#overlap) · [Training and reproduction](training.md)

A maize blade may disappear under another plant and reappear on the other side. If the detector assigns the two visible pieces to separate plants, the leaf model sees each in a different crop. If it merges two plants, the leaf model has to separate blades from both within one mask. We tested whether improving the predicted parent plant could help with these errors while keeping the leaf and attachment networks fixed.

**For overlapping leaves, try Plant ensemble.** It matched 28 of 97 marked crossings, compared with 22 for Leaf boundaries. The gain came from two images. **For small weeds, try Plant context.** It matched 613 of 1,321 tiny weed plants, compared with 590 previously. These are exploratory comparisons within one field. **Plant groups** is the default selected on validation. Its overall plant mask scores increased slightly, while its crossing count stayed at 22.

## Inspect a plant

1. Open **Dense weeds**, or load an overhead field photo. Choose **Plant instances** to see how the model divides the vegetation between plants.
2. In **Plant groups** or **Plant ensemble**, select **Review joins** when it appears. The tool centers a plant formed from two or more masks. Check it against **Photo only**. A join can incorrectly combine neighbors.
3. Switch to **Leaf instances**, select a blade and choose **Show parent plant**. Compare the same area with **Leaf boundaries**. The plant numbers may change. The two grouping modes record the number of masks entering each final group as `sourceMasks` in the JSON export.

| Field photograph | Leaf boundaries | Plant groups | Plant ensemble |
| --- | --- | --- | --- |
| [![Original maize row with weeds](photo.jpg)](photo.jpg) | [![Separate outlines on the right-hand maize plant](before.jpg)](before.jpg) | [![Right-hand fragments share a plant outline after grouping](groups.jpg)](groups.jpg) | [![Ensemble changes the outlines of the weeds near the top](ensemble.jpg)](ensemble.jpg) |

**Figure 1.** The same area in the **Plant instances** view at 4× magnification. In the previous prediction, an internal edge divides the rightmost maize plant near the whorl. The grouping pass removes that edge. The ensemble also changes several weed outlines above the maize. These are model predictions. The photograph alone cannot establish the true assignment at every crossing. RGB conversion and overlays from [WeedsGalore validation tile `2023-06-15_0956`, Celikkan et al. (2025), CC BY 4.0](../SOURCES.md#weedsgalore).

## Results and discussion

We trained three networks and evaluated 40 configurations on validation. We froze six comparisons before running the test set. **Plant groups** retained the existing B and Repair networks and added a second grouping pass after mask correction. **Plant ensemble** averaged B and the new Contact network before the same correction and grouping. **Plant context** replaced B with the new Context network and kept the earlier correction without a second grouping pass. The other two comparisons isolated alternative training approaches. [Full configuration records](selection.json) identify every combination.

**Table 1.** Plant segmentation on 26 test images. The 1,968 reference plants include 1,321 weeds whose visible bounding box measures less than 30 pixels along its longer side. Plant matches require the correct class and a mask intersection over union (IoU) of at least 0.50. F1 and panoptic quality (PQ) pool both foreground classes.

| Configuration | Predicted plants | Matched plants | Mask F1 (%) | Mask PQ (%) | Tiny weeds matched |
| --- | ---: | ---: | ---: | ---: | ---: |
| Leaf boundaries | 1,828 | 1,062 | 55.95 | 38.39 | 590 |
| Plant groups | 1,787 | 1,059 | 56.40 | 38.77 | 589 |
| Plant context | 1,871 | 1,093 | 56.94 | 39.12 | 613 |
| Contact with grouping | 2,016 | 1,078 | 54.12 | 37.04 | 608 |
| Plant ensemble | 1,869 | 1,071 | 55.82 | 38.39 | 599 |
| Recovery with grouping | 1,785 | 1,057 | 56.33 | 38.65 | 592 |

**Table 2.** Joint plant and leaf matching on 112 marked plants across 19 of the test images. Of 476 marked blades, 97 overlapped other foliage and 181 were small weed leaves with fewer than 150 marked pixels. Each column counts reference blades. A blade can belong to both subsets.

| Configuration | Correct parent among 97 | At least half the blade in that parent | Crossing matches / 97 | All matches / 476 | Small weed leaf matches / 181 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Leaf boundaries | 66 | 51 | 22 | 248 | 101 |
| Plant groups | 65 | 50 | 22 | 253 | 101 |
| Plant context | 71 | 57 | 23 | 256 | 106 |
| Contact with grouping | 62 | 52 | 24 | 238 | 96 |
| Plant ensemble | 68 | 56 | 28 | 249 | 99 |
| Recovery with grouping | 61 | 50 | 24 | 249 | 102 |

A crossing counts as matched only when the parent matches and a distinct predicted leaf on that parent reaches IoU ≥ 0.50. The first two columns indicate where the pipeline loses opportunities. With Plant ensemble, 29 of 97 blades lacked a matched parent. A further 12 had less than half their area in that parent. Of the 56 remaining, 28 met the joint criterion. Improving plant segmentation alone leaves substantial uncertainty about individual blade boundaries.

**Table 3.** Crossing matches by panel and class. The panels contain different plants but share photographs. The last two columns regroup the same 97 blades by class.

| Configuration | Main / 30 | Challenge / 39 | Additional / 28 | Maize / 18 | Weed / 79 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Leaf boundaries | 8 | 6 | 8 | 5 | 17 |
| Plant groups | 8 | 6 | 8 | 5 | 17 |
| Plant context | 8 | 7 | 8 | 3 | 20 |
| Contact with grouping | 9 | 5 | 10 | 6 | 18 |
| Plant ensemble | 10 | 6 | 12 | 6 | 22 |
| Recovery with grouping | 8 | 9 | 7 | 4 | 20 |

**Validation choice.** Plant groups increased crossing matches from 13 to 16 of 53 on validation. On test images it preserved exactly the same 22 crossing matches. It made 41 fewer plant predictions, with three fewer true matches and 38 fewer unmatched predictions. This accounts for a 0.45 percentage point increase in F1 (paired 95% interval −0.05 to 0.94). It gained eight marked leaves and lost three overall. The selection rule did not identify a consistent improvement at crossings.

**Exploratory alternatives.** Plant ensemble gained seven crossing matches and lost one. Of eight images containing marked crossings, two improved, one declined and five tied. The difference of 6.19 percentage points (22.7% to 28.9%) had a wide paired interval of −4.65 to 10.83. On the 25 plants marked as completely annotated (98 blades), leaf F1 fell from 65.57% to 63.74%. Plant context had the largest number of correctly matched parents among the 45 plants with crossings (34, compared with 31 previously). It gained 1.74 points in tiny weed recall (interval 0.68 to 2.87) but lost two of five maize crossing matches. Its higher parent coverage did not consistently translate into better leaf masks.

**Scope.** We retained the authors’ spatial split and used the same field test panels as earlier releases. AI-assisted outlines and visible overlap flags are approximate and lack independent expert verification. Most plants have partial leaf annotations, so the joint match fractions measure recovery of marked leaves. False positives outside these marks cannot be assessed from these fractions. Resampling whole photographs preserves within-photo dependence but cannot establish transfer across farms. The two optional modes were highlighted after inspecting the six results. Their intervals are descriptive and unadjusted for multiple comparisons. A new field with independently traced plant and leaf masks would provide a stronger test.

[Training, selection and metrics](training.md) · [Validation scores](validation.json) · [Test scores and paired records](results.json) · [Bootstrap estimates](intervals.json) · [Earlier leaf study](../overlap/README.md) · [Sources and license](../SOURCES.md)
