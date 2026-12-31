# How Field Scout Pro counts plants

**Field Scout Pro v1.1** replaces the v1.0 tiny weed detector with YOLO11s-seg. With Detail scan on, choose **Standard** for the validation-selected operating point, **Fewer alerts** for fewer boxes to inspect or **Wider search** to investigate possible misses. The three settings filter the same detections. [Compare the counts](https://konlavachmengsuwan.github.io/Field-Scout-Pro/#study) · [Decision rules](model-specifications.md#e-v11-tiny-weed-review) · [v1.1 results](results-and-discussion.md#v11-compared-with-v10)

## Original v1.0 field study

For the academic account, see [Materials and Methods](materials-and-methods.md) and the [technical supplement](model-specifications.md).

**What changes when the camera sees a whole row?** A small weed may occupy only a few pixels after resizing. Two neighboring potato plants can look like one connected canopy. Field Scout Pro tests whether a second look at selected scales helps resolve both problems. Each photograph is one observation. The app does not track plants between photographs.

## From pixels to individual plants

The browser limits the long edge to 2,048 pixels and runs ONNX models locally. With **Detail scan** off and the other defaults unchanged, the app uses the earlier Multi-Crop pipeline.

1. **Find plants.** A field model scans the scene at 1,280 pixels. Additional crop and overlap detectors propose plants that may share a canopy. DINOv2 ViT-S/14 image features feed classifiers that check crop identity and suggest names across eight crop groups and twelve weed species.
2. **Revisit small weeds.** With Detail scan on, a 1,920 × 1,088 photo yields eight overlapping windows up to 608 pixels square. The specialist examines each at 672 pixels. It can refine an existing box, reject a weak candidate or add a new weed. Newly added weeds can remain unnamed. A whole-plant close-up gives the identification model more detail.
3. **Separate potatoes.** A second specialist evaluates the full scene and selected windows at 1,024 pixels. The app combines detector confidence, agreement across scales and classifier evidence. It requires stronger evidence for an isolated potato than for a group. The resulting score ranks candidates and has no calibrated probability interpretation.
4. **Allocate visible pixels.** The app suppresses duplicate detections and checks whether enough unclaimed mask pixels remain to support each plant. Leaf predictions and their parent links support hierarchical views for sugar beet. A separate close-up model segments individual weed leaves.

## How the comparison was run

Both editions analyzed the same CropAndWeed photographs in offline Chrome with default thresholds of 40% for plants and leaves and 32% for weeds. Scoring used the exported detections **after** mask competition. The comparison measures the combined application. It cannot isolate either specialist's effect or establish mask accuracy.

| Evaluation group | Photos | Recording sessions | Purpose |
| --- | ---: | ---: | --- |
| Main test | 224 | 58 | Locate 2,128 weeds and 1,013 crops |
| Expanded test, including the main test | 231 | 60 | Check potato suggestions across scenes |
| Potato subset of the expanded test | 7 | 3 | Count and identify 19 potatoes |

The sampling favored weed coverage, crop-rich scenes and overlap. Performance may differ on other farms. Scoring matches boxes within the crop and weed groups separately, assigning pairs in descending intersection over union (IoU) order. Each box can match once at IoU ≥ 0.50. A potato counts as located with any matching crop detection. Naming it correctly also requires **Potato** as the first suggestion, including uncertain suggestions.

### Why the tiny-weed counts differ

A tiny box has a longer side strictly below 30 pixels. Matching precedes size filtering. A 31-pixel prediction matched to a 29-pixel label contributes to tiny-weed recall and falls outside tiny-prediction precision.

- **Recall** rose from 200/432 to 261/432. The new scan found 70 previously missed weeds and lost nine earlier matches.
- **Precision** moved from 235/598 to 295/730. Of 730 tiny predictions, 435 lacked a matching annotation. Review these detections before using the counts.

Paired resampling of recording sessions (5,000 draws) gave a 95% interval of +9.7 to +18.6 percentage points for the recall change and −2.4 to +4.0 points for precision. The data show no clear precision gain. No reference weed measured under ten pixels. Pixel size alone cannot establish physical distance.

### Why a better count may hide mistakes

On the seven potato photos, mean absolute count error fell from 1.00 to 0.43 plants per photo. Across all 231 photos, potato identification precision fell from 75% (12/16) to 57% (13/23). Only two photos had potato boxes overlapping by at least 10% of the smaller rectangle. In one eight-potato scene, suggestions increased from four to seven, yet only four matched in either version. False alarms can offset misses.

For exact definitions, see `work/detail/eval/Protocol.txt` and `score.py` in the v1.0 training kit. See also [Training and reproducibility](training.md).
