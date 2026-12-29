# Green cover on sugar beet field photos

For a field scout, visible green cover answers a narrow question. How much of this photograph looks like green foliage? A patch of weeds and a sugar beet can both add to this number. Shadows, yellowing leaves, warm soil, and green nonplant objects can bias the estimate.

## How the filter works

Use each pixel's original 8-bit RGB channels. Compute the excess green score `2 × G − R − B`. Mark a pixel if `G ≥ 16` and its score is at least 25. Cover is the percentage of pixels marked. The calculation uses no neural network. Testing at a different threshold, changing exposure or resampling the image can change the result.

## How we chose the default

We explored simple color rules using 120 training photos from [PhenoBench 1.1](https://www.phenobench.org/dataset.html) (Weyler et al.). The final search used 210 training photos, including those 120. We sorted the 1,407 original training image names, shuffled them with Python seed 6108 and used the first 210. We compared nine score cutoffs, each with three channel gates. All gates required `G ≥ 16`. Two also required `G > B` and either `10G ≥ 8R` or `10G ≥ 9R`. The unmodified score cutoff of 25 with the brightness floor gave the highest pooled intersection over union (IoU) on this training sample. We froze the rule before measuring its validation performance.

## What we measured

The PhenoBench validation split contains 772 photographs. We excluded the field example shown in the demo. The remaining 771 photographs each contain 1,024 × 1,024 pixels. The evaluation uses native PNGs with no resizing. All labeled crop and weed pixels, including partially visible plants (semantic IDs 1–4), count as foreground. The software computes a binary mask on each image independently.

| Measure | Result |
| --- | ---: |
| Pooled pixel IoU | 92.68% |
| Mean per-photo IoU | 85.43% |
| Pooled pixel precision | 96.42% |
| Pooled pixel recall | 95.98% |
| Mean labeled cover | 10.085% |
| Mean estimated cover | 10.039% |
| Mean absolute cover error | 0.236 percentage points |
| Mean signed error (estimate minus label) | −0.046 percentage points |
| 95th percentile of absolute cover error | 0.766 percentage points |

Pooled IoU divides the total overlap by the total union across photos. It gives more weight to scenes with more plant pixels. Mean per-photo IoU weights each photograph equally. The difference matters here. Pooled IoU for the three collection dates in order was 85.87%, 89.76% and 95.60%. Average labeled cover increased from 3.16% to 23.60% across these dates.

These results describe a single dataset and only the default color filter. They do not measure species identification, plant counts, individual leaf masks or performance on another farm. The reference implementation reads PNGs with OpenCV. Browser decoding and color management may differ.

## Repeat the check

The reference run used Python 3.12, NumPy 1.26.4 and OpenCV 4.11.0. Obtain a licensed PhenoBench 1.1 ZIP with the original split structure. Run the following in the directory containing `green_cover.py`. Each command prints aggregate JSON and leaves the archive intact.

```sh
python green_cover.py /path/to/PhenoBench.zip --tuning
python green_cover.py /path/to/PhenoBench.zip
```

The first command checks the final training-only threshold sweep. The second evaluates the fixed rule on the validation photographs.
