# [![Field Scout Pro — Try the live demo. Sugar beet detection and a separate weed close-up with 12 predicted leaf masks.](figures/field-scout-pro.jpg)](https://konlavachmengsuwan.github.io/Field-Scout-Pro/)

**[Run seven views on your own photo ↗](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html)** · [v1.1 study](https://konlavachmengsuwan.github.io/Field-Scout-Pro/) · [Measure cover](https://konlavachmengsuwan.github.io/Field-Scout-Pro/analyze.html) &nbsp; · &nbsp; [Guide](https://konlavachmengsuwan.github.io/Field-Scout-Pro/guide.html) &nbsp; · &nbsp; [Research poster (PDF)](docs/poster.pdf) &nbsp; · &nbsp; [Download ZIP](https://github.com/KonlavachMengsuwan/Field-Scout-Pro/archive/refs/heads/main.zip)

## Seven live views of your field

**Which leaves belong to which plant?** [Open the field tool](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html) and choose **Open field photo**. Use a straight-down view of young maize and weeds, or try the included field examples. Inspect the plant boxes and masks, then select a plant to check its leaves. Save an overlay, an ID map, measurements as CSV or the full hierarchy as JSON.

The seven views cover plant and leaf detection, semantic segmentation, plant panoptic segmentation, leaf instance segmentation and two ways to link leaves to plants, with and without class labels. **Soybean and cotton** have a separate mode for leaf boxes and leaf masks only.

Your browser loads the models automatically and processes the photo on your device. No account or model kit is required. The seven-view models use WeedsGalore, SoyCotton v3 and PS-Plant. All three datasets and the released browser weights use [CC BY 4.0](seven/SOURCES.md).

**Which mask should I try?** Start with [Plant groups](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html#parents), the new default for maize and weeds. Choose **Dense weeds** and **Review joins** to see where the model grouped fragments into one plant. Check the original photograph before accepting a join. Use **Leaf matching** to switch modes on the same image.

| Goal | Browser mode | Test result |
| --- | --- | --- |
| Inspect fragmented plants | [Plant groups](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html#parents) | Plant mask F1 rose from 55.95% to 56.40%. Overlapping leaf matches stayed at 22/97. |
| Separate crossing blades | [Plant ensemble](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html#blend) | 28/97 matched (28.9%), up from 22/97. Small weed leaf matches fell from 101 to 99 of 181. |
| Inspect small weeds | [Plant context](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html#context) | 613/1,321 tiny weed plants matched, up from 590. Plant mask F1 reached 56.94%. |

All comparisons use **Leaf boundaries** as the reference. Plant groups won on validation. The ensemble and context results are exploratory. Only eight test photos had marked overlaps, and the ensemble gained matches in two of them. Most crossings remain unresolved.

[Side-by-side field images and results](seven/parents/README.md) · [Three training runs and 40 validation settings](seven/parents/training.md) · [Paired uncertainty estimates](seven/parents/intervals.json)

**Earlier automatic leaf comparison.** [Open Leaf boundaries](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html#overlap) or choose **Dense weeds**. Select **Leaf instances** and **Inspect neighbors** to see where plants meet. Use **Photo only** to compare the edges. You can switch back to **Crowded leaves** on the same photo. Neither mode requires drawing.

Leaf boundaries matched **22 of 97 visibly overlapping leaves (22.7%)**, up from **17 (17.5%)** with Crowded leaves. Matches increased from 241 to 248 of 476 marked leaves overall and from 98 to 101 of 181 small weed leaves. The model still missed 75 marked crossings. These are exploratory joint plant and leaf matches on 19 images from one field. Closely inspect dense areas before using counts.

[Leaf boundaries study and field examples](seven/overlap/README.md) · [Four training runs and reproducible evaluation](seven/overlap/training.md) · [Paired uncertainty estimates](seven/overlap/intervals.json)

**Earlier automatic results.** On the same field panel, Crowded leaves matched **17 of 97 overlapping leaves**, up from 13 with Leaf detail. It matched **241 of 476** marked leaves overall, up from 216, and **98 of 181** small weed leaves, up from 87. Both methods matched 6 of 28 crossings on newly marked plants. Most overlapping leaves still went unmatched. These exploratory results use AI-assisted annotations from one maize field.

[Automatic comparison and images](seven/crowd/README.md) · [Three earlier training runs](seven/crowd/training.md) · [Test records](seven/crowd/results.json)

**Earlier Leaf detail mode.** Choose **Leaf detail** for the previous automatic outlines. To focus on one plant, use **Zoom to plant**. For optional manual assistance choose **Isolate plant** and draw a box. **Full photo** restores automatic analysis.

In the earlier comparison with Stem links, automatic matches on the main test panel rose from 92 to **155 of 288** marked blades and from 41 to **78 of 130** small weed blades. Automatic overlap results were mixed (3 to 2 of 30 and 3 to 5 of 39 in a second panel). Simulated user boxes yielded 6/30 and 10/39. These exploratory results come from AI-assisted annotations on one field. An extra segment may represent a false split.

[Before and after images, methods and results](seven/detail/README.md) · [Three training runs](seven/detail/training.md) · [Limits of assisted analysis](seven/detail/README.md#assisted-analysis-and-additional-plants)

**Follow a leaf toward its stem.** The earlier **Stem links** view draws a white point inside a blade, a coral dot at its estimated visible base and a yellow diamond where leaves appear to meet. Click a plant to isolate its connections. Export coordinates and distances in analysis pixels. The stem itself can be hidden.

In the earlier attachment study on 15 test photos, the model placed both endpoints within tolerance for **45 of 142** marked leaves, compared with **19 of 142** using mask geometry. Only 52 marked leaves had both a matching leaf and plant mask. Junction error fell for maize and rose for weeds. The AI-assisted reference marks are approximate. **Stem links** preserves the previous plant assignments.

[See the example and results](seven/stem/README.md) · [How we annotated and trained](seven/stem/training.md) · [Test records](seven/stem/results.json)

**Compare leaf matching.** Choose **Leaf instances**, select a leaf and click **Show parent plant**. Choose **Original** or **Updated** to compare the two pipelines. The update linked **229/277** marked leaf locations to the correct plant, compared with **135/277** previously. On the 179 locations both models covered, correct links changed from 135 to 141. Most of the gain came from finding additional leaves. These are AI-selected points on 87 plants in 18 test images. They favor visible leaves and cannot establish whole-leaf accuracy.

[Paired results and next experiments](seven/association/README.md) · [Matching methods](seven/association/methods.md) · [Original models](seven/README.md) · [Sources, credits and reuse](seven/SOURCES.md) · [Browser engine](seven/engine.md)

## Field Scout Pro v1.1

The original v1.1 detector and its tiny weed study are separate from the seven-view browser models. The following comparison applies only to the original detector.

**Can we reduce false alarms without missing more tiny weeds?** We tested five alternatives on field photographs. The selected detector produced **49 fewer false alarms** for tiny weeds than v1.0, but found **seven fewer labeled tiny weeds**. The average absolute error in the count fell by a quarter of a weed per photo.

Field Scout Pro detects crops and weeds, counts plants and segments individual leaves. In v1.1 you can change how many possible weeds to inspect while keeping the same model. A tiny weed has a box measuring **less than 30 pixels on its longer side** at the analyzed resolution.

| What would you like to try? | Where to start |
|---|---|
| Look for a weed among the sugar beets | [Inspect a weed](https://konlavachmengsuwan.github.io/Field-Scout-Pro/#v11), then switch between **Standard** and **Wider search**. These are saved outputs on a separate PhenoBench photo. |
| Check whether the change held across the field test | [Compare all five candidates and the control](https://konlavachmengsuwan.github.io/Field-Scout-Pro/#study) on 224 photos from 58 recording sessions. Inspect individual counts or download the [anonymous records](data/v11/paired.csv). |
| Estimate visible cover in your own photo | [Open the public analyzer](https://konlavachmengsuwan.github.io/Field-Scout-Pro/analyze.html). It uses the two compact segmenters or a green pixel rule, without a separate kit. |
| Inspect maize and weed plants in your own photo | [Run seven views](https://konlavachmengsuwan.github.io/Field-Scout-Pro/field.html) with the independent browser models. |
| Use the original detector and tiny weed settings | [Load the full kit](https://konlavachmengsuwan.github.io/Field-Scout-Pro/#load). The v1.0 ZIP runs Detail. Add the v1.1 detector to use the three new settings. |

Research prototype by **Konlavach Mengsuwan**

**[Materials and Methods](docs/materials-and-methods.md#v11-tiny-weed-study)** · **[Results and Discussion](docs/results-and-discussion.md#v11-compared-with-v10)** · [Training](training/v11/README.md) · [Reproduce the results](analysis/README.md) · [Image credits](docs/rights.md)

## Tiny weed detection in v1.1 versus v1.0

| Review setting | Tiny weeds found / 432 | Recall | Precision | Unmatched tiny boxes | Count MAE |
|---|---:|---:|---:|---:|---:|
| v1.0 Detail | 261 | 60.42% | 40.41% | 435 | 1.804 |
| **v1.1 Standard** | **254** | **58.80%** | **43.24%** | **386** | **1.554** |
| v1.1 Fewer alerts | 242 | 56.02% | 46.42% | 322 | 1.388 |
| v1.1 Wider search | 271 | 62.73% | 39.70% | 480 | 1.902 |

Start with **Standard** for routine review. Choose **Fewer alerts** to reduce the number of boxes you need to inspect. Choose **Wider search** when a missed plant matters more. Even with Fewer alerts, over half of tiny predictions lacked a match. Check each suggestion against the photo.

![Paired changes from v1.0 to v1.1 with 95% intervals. Tiny weed precision increased and count error fell. The intervals for recall and F1 include zero.](figures/v11-comparison.svg)

*Tiny weed outcomes on the 224 CropAndWeed test photographs. Count MAE is the mean absolute difference between predicted and labeled counts per photo. Boxes were matched before applying the size cutoff. Recall uses label size and precision uses prediction size. The intervals reflect 5,000 paired resamples of recording sessions.* [Recreate the figure](analysis/v11_figure.py) · [Compare all five candidates](docs/results-and-discussion.md#v11-compared-with-v10)

## Measure visible cover in a field photo

1. **[Open the analyzer](https://konlavachmengsuwan.github.io/Field-Scout-Pro/analyze.html)** and select a mode. Choose **Green cover** for any crop, **Sugar beet & weeds** for beet rows, or **Maize & weeds** for close overhead maize images.
2. Select **Open field photo** or drop a photo onto the example. Your photo stays on your device. Each crop model loads automatically in your browser, with no separate kit or account.
3. Switch between the original and the predicted mask. Check the visible cover estimates and save an overlay, a color mask or a CSV.

The two compact networks were trained from scratch. On 771 PhenoBench validation photos, pixel overlap (IoU) was **94.4% for sugar beet** and **64.8% for weeds**. On 26 WeedsGalore test images it was **58.3% for maize** and **65.6% for weeds**. These measurements describe pixel classes in the cover analyzer. The maize test comes from one drone survey field. Phone camera performance is unknown. The beet model is for noncommercial evaluation. [Training, measurements and terms](scout/README.md).

## Explore the seven field views

The full application combines whole-photo detection, closer scans of small plants and a review of overlapping crops. The gallery below preserves the v1.0 examples. The [v1.1 comparison](https://konlavachmengsuwan.github.io/Field-Scout-Pro/#v11) uses a second sugar beet photo so you can switch between actual outputs on the same image.

![The Field Scout Pro interface with seven selectable views, a sugar beet's individual leaves highlighted in the center and plant counts on the right](figures/workspace.jpg)

*Figure 1. The offline application on a PhenoBench validation image. The colored leaves belong to one selected sugar beet. The right panel reports model predictions for the whole photo. [Image credits and terms](docs/rights.md).*

1. **[Open the gallery](https://konlavachmengsuwan.github.io/Field-Scout-Pro/#views)** and drag the divider across the sugar beet row. Switch between plant detection, leaf masks and the other field views. Select **Weed close-up** for an individual plant.
2. **[Check the counts](https://konlavachmengsuwan.github.io/Field-Scout-Pro/#evidence)** and compare photos **088** and **197**. Look at how many potato suggestions matched the labels. A closer count can still include incorrect detections.
3. **[Run the original kit on your own photos](https://konlavachmengsuwan.github.io/Field-Scout-Pro/#load)** in desktop Chrome or Edge. Click **Choose v1.0 kit** and select `Training/Field-Scout-Detail-Models-and-Tests.zip` from v1.0. Choose **Add v1.1 detector** and select `Training/trained/B.onnx` from v1.1. Open Field Scout Pro and select **Open photos**. Keep **Detail scan** enabled to switch tiny weed settings.

For offline examples and documentation, extract the [project ZIP](https://github.com/KonlavachMengsuwan/Field-Scout-Pro/archive/refs/heads/main.zip) and open `index.html` or `guide.html`. To run the new field tool locally, serve the extracted project with `python -m http.server 8000 --bind 127.0.0.1` and open `http://127.0.0.1:8000/field.html`. The download includes the compact networks, interactive examples, anonymized counts, application source, training scripts and analysis code. The full inference kit, v1.1 detector weights and training datasets are separate. [Local build and tensor specifications](app/README.md) · [Distribution and image credits](docs/rights.md)

## What can I do with the full kit?

| Field question | Suggested workflow | What to check |
|---|---|---|
| Where might small weeds be hiding? | Keep all five scan switches on, then inspect tiny weed boxes against the original. | Look closely at stones, shadows and plant fragments. |
| How many crops are visible in a plot? | Review nearby plants and export **Crop counts** as CSV. | Inspect touching canopies. Separate photos can show the same plant twice. |
| Which leaves belong to this beet? | Select a plant in **Hierarchical panoptic** and inspect its linked leaves. | Check missing leaves and links between adjacent plants. |
| Which weed might this be? | Open **Plant ID & leaves** with a single, clear close-up. | Compare the first three names against the specimen. Species outside the list can still receive a high score. |
| Can I use the output for phenotyping? | Save class, plant and leaf ID masks as PNG, plus plant and leaf tables. | Mask area is measured in image pixels. Physical area requires independent calibration. |

### Seven views of the same field

| View | What it shows |
|---|---|
| [Plant detection](figures/plants.jpg) | One bounding box per predicted plant. |
| [Leaf detection](figures/leaves.jpg) | Boxes around individual beet leaves. |
| [Semantic segmentation](figures/sem.jpg) | A category for each pixel, useful for estimating visible cover. |
| [Panoptic segmentation](figures/pan.jpg) | A category and an individual plant ID. |
| [Leaf instance segmentation](figures/leaf.jpg) | A separate visible mask for each predicted beet leaf. |
| [Hierarchical panoptic segmentation](figures/hier.jpg) | Plant classes, individual plants and their linked leaves. |
| [Hierarchical class-agnostic plant–leaf segmentation](figures/agn.jpg) | Leaf links based on overlap without requiring the parent to be a beet. Links on other crops are experimental. |

| Field photograph | Plant detection | Individual beet leaves |
|:---:|:---:|:---:|
| ![Original sugar beet row](figures/field.jpg) | ![Plant boxes](figures/plants.jpg) | ![Beet leaf instances](figures/leaf.jpg) |

*Figure 2. On this PhenoBench photo the application counted 9 crops, 5 weeds and 49 beet leaves. The reference masks contain 8 crops, 7 weeds and 57 leaves. These are counts from one example. The paired field evaluation below uses a different dataset.*

### A separate view for weed leaves

| Single-plant close-up | Predicted leaf instances |
|:---:|:---:|
| ![Red-root amaranth close-up](figures/amaranth.jpg) | ![Twelve predicted leaf masks](figures/amaranth-leaves.jpg) |

*Figure 3. The close-up classifier ranked red-root amaranth (Amaranthus retroflexus) first. A separate model outlined 12 leaves at the default 48% threshold. This CropAndWeedAndLeaf example illustrates a clear close-up. Field-wide weed leaf accuracy remains unmeasured.*

<details>
<summary><b>Which plants can the identification models suggest?</b></summary>

**Eight crop groups** — maize, sugar beet, pea, pumpkin, potato, sunflower, faba bean and soybean.

**Twelve weed species** — maple-leaf goosefoot, black-bindweed, red-root amaranth, white goosefoot, thornapple, creeping thistle, field sowthistle, redshank, cornflower, common corncockle, ribwort plantain and copse bindweed.

The [class definitions](app/labels.json) include scientific names. The model ranks a fixed list. A newly located tiny weed may have no species suggestion. Photographing a single plant at closer range can give the classifier more information.
</details>

## Materials and Methods

We retained ten of the eleven v1.0 models and varied the tiny weed component. We compared a retrained small detector, a larger YOLO11s-seg detector, a finer prediction grid, additional training on false detections and a patch classifier. We also recalibrated v1.0 to measure the effect of changing decision rules alone.

We selected **candidate B** on 204 validation photographs from 53 sessions. The selection rule prioritized settings meeting the accuracy and false alarm criteria, then ranked them by F<sub>1.25</sub>, which gives more weight to recall than precision. We froze the settings before comparing all candidates on 224 test photographs from 58 sessions. The same test panel had been used during earlier development. Performance on new farms remains uncertain.

We evaluated the cover analyzer separately. Two compact networks estimated crop and weed cover using PhenoBench and WeedsGalore. We compared predicted and labeled pixels and measured the absolute error in visible cover per photograph.

**[Read the full Materials and Methods](docs/materials-and-methods.md)** · [Model training and decision rules](docs/model-specifications.md) · [Read in the browser](https://konlavachmengsuwan.github.io/Field-Scout-Pro/guide.html#materials)

### Field analysis workflow

```mermaid
flowchart TD
    A["Field photograph"] --> B["Whole-scene crop and weed detection"]
    A --> C["YOLO11s-seg windows for tiny weeds"]
    A --> D["Potato and neighboring crop checks"]
    B --> E["Merge candidate boxes and masks"]
    C --> L["Fewer alerts, Standard or Wider search"]
    L --> E
    D --> E
    E --> F["Check identities with DINOv2 features"]
    E --> G["Resolve shared pixels and link beet leaves"]
    F --> H["Seven field views and per-photo counts"]
    G --> H
    A --> I["Select one weed or open a close-up"]
    I --> J["Rank 12 species and segment weed leaves"]
    H --> K["Human review and CSV or PNG export"]
    J --> K
    classDef special fill:#e3efd3,stroke:#307356,color:#153e34
    class C,D,J special
```

The original offline kit coordinates **11 ONNX models**. Eight YOLO11n-seg models and one YOLO11s-seg model cover plant and leaf tasks at different scales. A refinement model and a multi-output identity model complete the pipeline. The same predictions support several views. Identity scores also help reject conflicting proposals during processing. See the [inference rules](docs/model-specifications.md#d-inference-and-instance-assembly) and [model inventory](app/README.md).

## Results on held-out field photographs

[Full results, figures and study comparisons](docs/results-and-discussion.md) · [Paired uncertainty estimates](docs/results-and-discussion.md#field-detection-and-counts)

The main comparison covers **224 CropAndWeed photos from 58 recording sessions**, with **2,128 labeled weeds** and **1,013 labeled crops**. We matched predicted boxes to reference boxes once within each plant group at intersection over union (IoU) ≥ 0.50. Recall measures the fraction of labels found. Precision measures the fraction of predictions that matched.

For all weed sizes combined, count MAE fell from **2.808 to 2.594** per photo with v1.1 Standard. The crop totals were unchanged. The new evaluation addresses detection and counting. It did not retest species identification, leaf segmentation or the two public cover models.

### Earlier comparison of Multi-Crop and v1.0 Detail

The original experiment asked what changed when two specialist scans were added to Multi-Crop. Its potato extension included seven additional photographs. These results provide the baseline for v1.1.

| Outcome | Multi-Crop | v1.0 Detail |
|---|---:|---:|
| Tiny weed recall | 46.3% (200/432) | **60.4% (261/432)** |
| Tiny weed precision | 39.3% (235/598) | 40.4% (295/730) |
| Tiny predictions without a match | 363 | 435 |
| All weed recall | 64.6% | 69.1% |
| All weed precision | 63.5% | 63.3% |
| Weed count error, plants per photo | 2.55 | 2.81 |
| Crop recall | 83.1% | 83.1% |
| Crop precision | 88.1% | 87.5% |
| Crop count error, plants per photo | 0.60 | 0.60 |

Count errors are mean absolute errors, so lower is better. A tiny box has a longer side **under 30 pixels** at the evaluation resolution of 1,920 × 1,088. We match before filtering by size. A 31-pixel prediction can match a 29-pixel label, which explains why tiny precision and recall have different numerators.

![Recall and precision by weed size for both versions, with the largest recall change below 30 pixels](figures/scale.svg)

*Figure 4. Detail found 70 tiny weeds that Multi-Crop missed and missed nine that Multi-Crop found. The net recall gain was **14.1 percentage points** (95% paired session bootstrap interval +9.7 to +18.6). The interval for the precision change spanned zero (−2.4 to +4.0 points). [Plot data](data/weed_bands.csv) · [Rebuild the figure](analysis/plot.py).*

### Potato plants explain why counts can mislead

We extended the comparison to **231 photos across 60 sessions**. Seven photos contained 19 potatoes. Only two met the overlap criterion, an intersection covering at least 10% of the smaller box. The two versions located 3 and 4 of the 7 overlapping potatoes, respectively.

| Anonymous case | Reference potatoes | Multi-Crop suggestions / correct | Detail suggestions / correct |
|---|---:|---:|---:|
| 088 | 5 | 2 / 2 | 3 / 3 |
| 197 | 8 | 4 / 4 | 7 / 4 |

In case 197 the count moved closer to eight while the number of correct matches stayed at four. Mean absolute potato count error fell from 1.00 to 0.43 on the seven potato photos, yet potato identification precision across all 231 fell from 75.0% to 56.5%. Larger independent tests are needed before drawing conclusions about overlapping potatoes.

## Discussion

The v1.1 detector found 17 tiny weeds missed by v1.0 and lost 24 earlier matches. Precision improved by 2.82 percentage points (95% interval +0.34 to +5.07), while the interval for the recall change included both a loss and a gain (−4.26 to +1.66 points). Standard reduced both the number of unmatched boxes and the average count error.

In the earlier comparison with Multi-Crop, the Detail scan helped most with weeds below 30 pixels. It found 61 more labeled weeds in that size group and produced 72 more unmatched tiny predictions. Across all weed sizes, the absolute count error fell on 32 photographs, rose on 60 and stayed the same on 132. A scout looking for missed weeds may benefit from the extra locations. A stand count still requires checking individual plants.

The cover models illustrate a related distinction between finding plants and measuring cover. On 771 sugar beet validation images, the compact network estimated total weed cover more closely than ERFNet and DeepLabV3+ on average, while both reference models located a larger fraction of the weed pixels. An accurate total can hide mistakes in the map.

**[Read Results and Discussion](docs/results-and-discussion.md)** · [Compare with previous studies](docs/results-and-discussion.md#comparison-with-previous-studies) · [View the illustrated article online](https://konlavachmengsuwan.github.io/Field-Scout-Pro/guide.html#results)

## Technical setup and training

### Check the published numbers

From the repository root, use Python 3.10 or later. These checks require no GPU, model files or additional Python packages.

```sh
python analysis/reproduce.py
python -m unittest discover -s analysis
python training/check_records.py
python training/v11/run_study.py
```

For the v1.1 metrics and 152 paired intervals, install NumPy 1.26.4 in a Python 3.12 environment and run `python analysis/v11.py`. Run `python analysis/v11_figure.py` to regenerate the comparison plot. The [analysis guide](analysis/README.md) explains how to verify the post-matching calculations. Repeating the original image analysis requires the licensed inputs.

### Run or retrain the models

The [local builder](app/README.md) accepts the same two files as the browser. Choose a new output file outside this checkout.

```sh
python app/build.py "../Field Scout Pro v1.0/Training/Field-Scout-Detail-Models-and-Tests.zip" --detector-v11 "../Field Scout Pro v1.1/Training/trained/B.onnx" -o "../Field-Scout-Pro-v1.1.html"
```

**v1.1 detector B** started from a COCO-pretrained YOLO11s-seg checkpoint. We trained for 17 epochs on 2,151 windows with batch size 12, initial learning rate 0.00085 and seed 993. Training used 608-pixel inputs and inference used 672-pixel inputs. We exported the best validation checkpoint. See the [five training logs and replay commands](training/v11/README.md) for all candidates.

**Earlier v1.0 training runs** supplied the baseline detector and the potato component retained in v1.1.

| Fine-tuning parameter | Tiny weed specialist | Potato specialist |
|---|---:|---:|
| Starting checkpoint | `distance.pt` | `multi.pt` |
| Training / validation views | 2,151 / 184 | 1,088 / 145 |
| Training / inference side, pixels | 608 / 672 | 768 / 1,024 |
| Epochs / batch size | 17 / 18 | 19 / 13 |
| Initial learning rate | 0.00065 | 0.00045 |
| Seed | 993 | 865 |
| Export | Best validation checkpoint | Final epoch |

Both runs used AdamW, cosine learning-rate decay, mixed precision and a one-epoch warm-up. Exports used ONNX opset 17. The reference training system used Python 3.12, PyTorch 2.8.0 with CUDA 12.8, Ultralytics 8.3.228 and an RTX 4070 SUPER. The training scripts allow nondeterminism.

- [Training instructions](docs/training.md) cover data preparation, augmentation, calibration and full-kit commands.
- [Experiment source](training/README.md) includes the two training pipelines, [tiny weed log](training/records/tiny.csv), [potato log](training/records/potato.csv) and synthetic tests.
- [Application source](app/README.md) describes the local runtime and input requirements. Regenerate the browser example data with `python app/package_demo.py` after changing the app or the paired counts.

## Limits and intended use

The evaluation sampled particular recording sessions and growing conditions. New soils, crops, cameras and growth stages can change performance. Pixel size alone cannot establish distance. The field comparison measures boxes and counts. It cannot establish mask accuracy or species accuracy across all classes.

Use the outputs to prioritize field inspection. Verify uncertain plants and counts before making management decisions. For a new field trial, reserve entire sessions for validation, annotate a sample independently and report missed plants and extra detections alongside count error.

## Data and acknowledgments

- [CropAndWeed](https://github.com/cropandweed/cropandweed-dataset) by Steininger et al., WACV 2023, supplied the field evaluation data.
- [PhenoBench](https://www.phenobench.org/dataset.html) by Weyler et al. supplied the beet imagery and leaf annotations.
- [CropAndWeedAndLeaf](https://doi.org/10.5281/zenodo.20116408) by Martinko et al., © AIT 2026, supplied the weed close-up and leaf supervision.
- [SoyCotton v3](https://doi.org/10.6084/m9.figshare.28466636.v3) by Thiago Henrique Segreto Silva supplied leaf masks and a cotton example under [CC BY 4.0](seven/SOURCES.md).
- [WeedsGalore](https://github.com/GFZ/weedsgalore) by Celikkan et al., WACV 2025, supplied the maize training images and maize example under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The sugar beet and amaranth illustrations include browser captures, a converted field photograph, reference boxes and predicted views. They follow [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) as described in the [image credits, licensing notes and dependency references](docs/rights.md). Those terms apply to the credited illustrations. This project has no blanket software license.
