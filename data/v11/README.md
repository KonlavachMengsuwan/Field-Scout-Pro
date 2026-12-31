# Field Scout Pro v1.1 comparison data

The primary evaluation comprises 224 field photographs from 58 recording sessions. All systems used the same photos. The seven supplementary v1.0 potato photographs belong only to the earlier expanded evaluation. [Study design](../../docs/materials-and-methods.md) · [Results and Discussion](../../docs/results-and-discussion.md) · [Data terms](../../docs/rights.md)

## Check the results

Run from the repository root with Python 3.10 or later and NumPy 1.26.4.

```sh
python analysis/v11.py
```

The [analysis script](../../analysis/v11.py) checks the v1.0 counts against the earlier release, reviews model selection from the validation finalists, and recomputes all nine sets of pooled test measurements. It also reproduces eight contrasts with v1.0, each with 19 paired 95% intervals. No model downloads are necessary.

These data support a check of the calculations after matching. They exclude source images, source identifiers, coordinates and individual plant annotations. Repeating the original image analysis, the matches or the full validation search requires separate access to the research inputs. The aggregate size-band and match-transition records allow consistency checks. Individual match transitions cannot be reconstructed from anonymous photo totals alone.

## Systems and settings

| Key | System |
|---|---|
| `old` | Original v1.0 Detail Edition at its published settings |
| `control` | Same v1.0 detector retuned on validation photos, excluded from selection |
| `A` | Retrained YOLO11n-seg |
| `B` | YOLO11s-seg, selected for v1.1 Standard |
| `C` | Compact segmentation detector with an extra stride-4 prediction level |
| `D` | C with additional training on hard negatives |
| `E` | D plus a three-class verifier for candidate image patches |
| `strict` | B with the Fewer alerts setting |
| `wide` | B with the Wider search setting |

The five candidates were compared at settings selected on 204 validation photos from 53 sessions. All settings were fixed before testing. The two optional review settings use the same fitted detector as Standard.

## Photo-level file

[paired.csv](paired.csv) has one row per primary photograph. Within each row, all nine outcomes correspond to the same image. Shared fields are `photo`, `session`, `stratum` and four `*_ref` columns. The remaining fields start with a system key and an underscore, such as `B_tiny_hit`.

| Field or suffix | Definition |
|---|---|
| `photo` | Anonymous comparison ID |
| `session` | Anonymous recording session used for paired resampling |
| `stratum` | Original source stratum, 1 or 2. Additional views inherit their session’s stratum. |
| `crop_ref`, `weed_ref` | Number of eligible reference crops and weeds |
| `tiny_ref` | Weed references with a longest box side under 30 pixels |
| `small_ref` | Eligible weeds 30–159 pixels long, shorter side of at least 20 pixels, aspect ratio at most 3, at least two pixels from the image border |
| `crop_pred`, `weed_pred`, `tiny_pred` | Numbers of predicted crops, weeds and tiny weeds |
| `crop_hit`, `weed_hit`, `tiny_hit`, `small_hit` | Numbers of matched references in the respective groups |
| `tiny_pred_hit` | Tiny predictions matched to a reference weed of any size |
| `tiny_same` | Matched pairs with both boxes under 30 pixels |

**Linkage to v1.0.** The session numbers and historical counts correspond to the primary rows of [paired_counts.csv](../paired_counts.csv). Session 6 contains three historical IDs (012, 111 and 224) with identical values in all 40 historical measurement fields. Some later detections differ. To avoid assigning an unsupported one-to-one link, the three comparisons have new IDs 232–234. Treat the two sets of IDs as equivalent only as a group. Two other historical rows in session 42 (038 and 216) are indistinguishable across all reported systems. Their order has no effect on any reported result.

## Aggregate file

[summary.json](summary.json) uses fractions for rates. Count errors and biases are in plants per photo.

| JSON field | Contents |
|---|---|
| `winner` | System selected on validation photos |
| `results` | Configurations and test scores for v1.0, the retuned control and A–E |
| `profiles` | Test scores for Standard, Fewer alerts and Wider search. `standard` repeats `results.B`. |
| `validation` | Validation results at the selected settings, including selection tier and weighted F score for each finalist |
| `paired` | Paired candidate-minus-v1.0 differences and session intervals for each system except the baseline |
| `bands` | Test counts and rates by longest side, in pixels. The 30–159 band includes all shapes and border positions. |
| `changes` | Tiny and other reference matches retained, gained or lost relative to v1.0, grouped by reference size |

The `config` object records the admission threshold for extra boxes (`cut`), the paired-candidate threshold (`matched`), minimum area for new boxes (`minArea`, in square pixels), geometry adjustment (`blend`), fallback confidence (`floor`), maximum side of an additional box (`limit`, pixels) and patch verifier weight (`verify`).

Matching pairs crop and weed boxes separately, across sizes, at intersection over union of 0.50 or higher. Each box can participate in at most one pair. Recall uses the reference size. Precision uses the prediction size. Consequently, `tiny_hit` and `tiny_pred_hit` may differ. The harmonic mean F1 combines those two rates. False positives are unmatched predictions against the available labels. The `false_matches_to_crops` field counts unmatched weed predictions spatially paired to crop references, which alone cannot establish species confusion.

For every photograph, count error equals the predicted total minus the reference total. Bias averages these signed errors. MAE averages their absolute values. All photos contribute, including those without a target. Intervals use 5,000 stratified, paired resamples of whole sessions, drawing 19 and 39 sessions respectively with replacement and seed 6259. The point estimate uses the original panel. The interval ends use the 2.5th and 97.5th percentiles of finite differences. Multiply a rate difference by 100 for percentage points.
