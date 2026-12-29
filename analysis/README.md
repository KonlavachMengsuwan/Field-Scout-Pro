# Reproduce the field comparison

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
