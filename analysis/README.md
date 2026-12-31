# Reproduce the field comparison

## v1.1 against v1.0

Use Python 3.12 and NumPy 1.26.4 to recalculate the nine test configurations and all 152 paired intervals. The plot generator uses only the Python standard library.

```sh
python analysis/v11.py
python analysis/v11_figure.py
python v11/bundle.py
```

The first command validates [post-matching counts](../data/v11/README.md) against the [reference summary](../data/v11/summary.json), including 5,000 session resamples with seed 6259. The next two regenerate [Figure 1A](../figures/v11-comparison.svg) and the [interactive comparison](https://konlavachmengsuwan.github.io/Field-Scout-Pro/#study). The image in the interactive example comes from PhenoBench and contributes no records to this test. [Image and box provenance](../docs/rights.md).

## Earlier Multi-Crop and v1.0 comparison

From the repository root, run these checks with Python 3.10 or later. They need no model files, network access or third-party packages.

```sh
python analysis/reproduce.py
python -m unittest discover -s analysis
```

The first command checks the counts, compares every computed value with [metrics.json](../data/metrics.json), checks the point differences in [session_intervals.json](../data/session_intervals.json), and prints the two comparisons below. A failed check exits with an error. Add `--write` to replace `metrics.json` with the computed results.

These files let readers audit arithmetic **after matching**. They contain no images, annotations, coordinates, source filenames or model files. They cannot rerun inference, verify individual matches or measure segmentation quality.

## Reading the results

Run `python analysis/plot.py` to regenerate the [size comparison](../figures/scale.svg) directly from both CSV files. The upper bar in each group represents Multi-Crop and the lower bar represents Detail. The four size bands are mutually exclusive.

| Weeds below 30 pixels, 224 photos | Multi-Crop | Detail |
| --- | ---: | ---: |
| Matched references / all references (recall) | 200/432 | 261/432 |
| Matched predictions / all predictions (precision) | 235/598 | 295/730 |
| Unmatched predictions | 363 | 435 |

Detail recovered 70 tiny weeds that Multi-Crop missed and missed 9 that Multi-Crop found. Both detected 191. The net increase of 61 detections came with 72 more unmatched predictions. At the 30-pixel boundary a 29-pixel reference can match a 31-pixel prediction. That match contributes to tiny recall and to precision in the next size band.

| Potato measures | Multi-Crop | Detail |
| --- | ---: | ---: |
| Overlapping plants located, 2 photos | 3/7 | 4/7 |
| Complete pairs located, 2 photos | 0/4 | 1/4 |
| Count MAE, 2 crowded photos | 3.50 | 1.50 |
| Count MAE, all 7 potato photos | 1.00 | 0.43 |

Two crowded examples are too few to establish an improvement on other farms. Mean absolute error (MAE) averages the absolute difference between predicted and reference counts per photo. For potatoes this includes every potato in the photo, even a plant outside a qualifying pair. Misses and false alarms can cancel in the count.

## Study design

Both editions processed the same full-resolution 1,920 × 1,088 CropAndWeed photos in an offline browser with overlap review enabled. The thresholds were 0.40 for plants and leaves and 0.32 for weeds. Scoring used the final filtered detections. Within each photo, the scorer ranked candidate box pairs by decreasing intersection over union (IoU), accepting one-to-one matches at IoU ≥ 0.50. It matched crops and weeds separately across all sizes. A crop match could have any crop name. Unsupported or unlabeled plants can generate unmatched predictions.

| Key in metrics.json | Inclusion rule | Photos | Purpose |
| --- | --- | ---: | --- |
| `combined` | `main = 1` | 224 | Primary crop and weed comparison across 58 sessions |
| `all` | Every row | 231 | Includes seven additional photos to check potato suggestions across 60 sessions |
| `potatoes` | `potato_ref > 0` | 7 | All 19 potatoes across three sessions |
| `potato_overlap10` | `pairs_ref > 0` | 2 | Includes 13 potatoes, seven in qualifying pairs |

The sets overlap. The primary set includes 93 photos selected for weed coverage, 108 crop-rich photos and 23 additional photos selected for overlap in crops other than soybean. Three of the seven potato photos already belong to the primary set. Selection by plant content limits extrapolation to unsampled fields.

## Data dictionary

[paired_counts.csv](../data/paired_counts.csv) has one row per photo. `photo` and `session` are anonymous integer IDs. The two sets of prediction fields start with `multi_` and `detail_`. The suffixes below describe both editions.

| Field | Meaning |
| --- | --- |
| `*_ref` | Reference count in the named group, shared by both editions |
| `*_pred`, `*_hit` | Predictions and matched references, respectively |
| `tiny_pred_hit` | Matched tiny predictions, regardless of reference size |
| `tiny_added`, `tiny_lost` | Tiny references detected only by Detail and only by Multi-Crop, respectively |
| `potato_pred` | First suggestions of potato, including uncertain suggestions |
| `potato_hit`, `potato_named` | Potato references matched by any crop detection and the subset correctly named |
| `overlap_*` | Unique potato plants in at least one pair whose reference boxes intersect over ≥10% of the smaller box area |
| `pairs_*` | Qualifying potato pairs. Both plants need distinct detections for a hit and both must be correctly named for `pairs_named` |

[weed_bands.csv](../data/weed_bands.csv) gives a second, aggregate breakdown of the **primary** photos by longer box side in pixels. `under_30` combines the three smallest bands. `30_to_159` combines the next two. Avoid double counting these totals. `within_band_matches` counts only matches whose two boxes fall in the specified band. A zero denominator yields `null` in JSON. No reference weed measured under 10 pixels. Pixel size alone does not establish camera distance.

The `tiny` fields use a strict cutoff below 30 pixels. The separate `small` fields use a longer side of 30–159 pixels, a shorter side of at least 20 pixels, an aspect ratio of at most 3 and a margin of at least two pixels on every side. This narrower subset differs from the full 30–159 band.

## Optional interval replay

Run this in a Python 3.10–3.12 environment to verify the archived interval endpoints with the NumPy version used for the replay.

```sh
python -m pip install numpy==1.26.4
python analysis/bootstrap.py
```

Each of 5,000 draws resamples entire recording sessions with replacement within two strata of 19 and 39 sessions (`stratum` 1 and 2, respectively). Overlap photos stay in their original sessions. Stratum 3 contains two additional sessions outside the primary set. Both editions use identical weights in every draw. The random seed is 6259. The 2.5th and 97.5th percentiles of Detail minus Multi-Crop give the paired 95% interval. The script prints rate changes in percentage points and crop count MAE changes in plants per photo. JSON stores rates as fractions. These intervals describe variation among the sampled sessions and cannot capture differences in new growing conditions.

## Results and Discussion

The [results article](../docs/results-and-discussion.md) uses three distinct sources of evidence. The paired field data record final detections after matching. Component summaries describe individual checkpoints and earlier releases. The two compact networks and the green filter have their own pixel-level evaluations.

### Recreate the paired analysis and plots

Use NumPy 1.26.4 as above. The first command prints JSON with paired changes, named cases and exploratory intervals. It checks all eight original bootstrap outcomes before reporting additional estimates. The second command regenerates Figures 1 and 3 from the counts and confusion matrices. The third rebuilds Figure 2.

```sh
python analysis/paired_changes.py
python analysis/results_figures.py
python analysis/plot.py
```

Signed error is the predicted count minus the reference count. We compared absolute errors within photographs, counting ties separately. For weed F1, each draw used twice the weighted number of matches divided by the weighted total of references and predictions. We retained the original session strata, seed and 5,000 draws for the new intervals. The case listing contains all potato-positive photographs and the primary photographs with a change in crop count.

### Compare PhenoBench on the same images

Obtain the original [PhenoBench 1.1 labels](https://www.phenobench.org/dataset.html) and the two [semantic segmentation validation ZIPs](https://github.com/PRBonn/phenobench-baselines#predictions) for ERFNet and DeepLabV3+. Use NumPy 1.26.4 and OpenCV 4.11.0. Replace the three paths with your local copies.

```sh
python analysis/rescore_phenobench.py /data/PhenoBench.zip /data/erfnet-val.zip /data/deeplab-val.zip
```

The script checks the prediction archives, decoded label digest and all 772 names before reporting the 771-image comparison. It prints [aggregate results](../data/phenobench-baselines.json) for the three-class task at 512 pixels and the vegetation task at 1,024 pixels. The two resolutions use separate confusion matrices. Reference classes are rows. The script reads only local files and writes no images. [Browser evaluation commands](../scout/README.md#training-and-verification) give the Field Scout Pro measurements.

### Rebuild the maize error examples

With the original WeedsGalore archive, Node.js 24, Matplotlib 3.10.7, NumPy and OpenCV, run the following command. The source loader verifies the archive hash.

```sh
python analysis/maize_examples.py /data/weedsgalore-dataset.zip
```

The script uses the published WebAssembly engine, compares its pooled confusion matrix against the [maize report](../scout/maize-metrics.json) and ranks the 26 images by total errors, breaking ties in test-list order. It writes [Figure 4](../figures/maize-errors.png). See [image credits](../docs/rights.md) for attribution and changes. The two prior-study maize baselines in Table 7 come from [Celikkan et al., Table 3](https://arxiv.org/pdf/2502.13103#page=6).

### Interpret the archived component records

[Component results](../data/component_results.json) contains aggregate extracts. Its `sources` field lists the original kit paths. The two `offline` summaries distinguish joint matching for crop identification from crop-only matching for localization. For each crop, `reference` counts labels, `detected` counts localized crops, `issued` counts predictions carrying that name, `named` counts references jointly matched to a named crop, and `right` counts correct first choices. The all-crop 10% overlap analysis uses 224 photographs. The potato 25% sensitivity analysis uses the expanded 231.

The `initial_pro` records use the original class-aware configuration and its class-agnostic variant at thresholds of 0.40, including all 772 official validation tiles. Scores use true-positive, false-positive and false-negative counts (`tp`, `fp` and `fn`). The plant panoptic quality scalar also depends on the sum of IoUs of the matched masks. The weed-leaf and identification records retain their original test denominators. In `field_weed_id`, `prior` and `field` refer to the two heads applied to identical annotated regions. The `eligible_small` subset required a longer side of 30–159 pixels, a short side ≥ 20 pixels, an aspect ratio ≤ 3 and a two-pixel image margin.

The public extracts support recalculation of rates. Reconstructing the original matches or the summed mask IoUs requires the licensed inputs and archived predictions.
