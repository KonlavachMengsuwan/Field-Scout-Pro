# [![Field Scout Pro — Try the live demo. Sugar beet detection and a separate weed close-up with 12 predicted leaf masks.](figures/field-scout-pro.jpg)](https://konlavachmengsuwan.github.io/Field-Scout-Pro/)

**[Analyze your photo ↗](https://konlavachmengsuwan.github.io/Field-Scout-Pro/analyze.html)** &nbsp; · &nbsp; [Live demo](https://konlavachmengsuwan.github.io/Field-Scout-Pro/) &nbsp; · &nbsp; [Guide](https://konlavachmengsuwan.github.io/Field-Scout-Pro/guide.html) &nbsp; · &nbsp; [Research poster (PDF)](docs/poster.pdf) &nbsp; · &nbsp; [Download ZIP](https://github.com/KonlavachMengsuwan/Field-Scout-Pro/archive/refs/heads/main.zip)

**Field Scout Pro** detects crops and weeds, counts plants and segments individual leaves in field photographs. Explore eight interactive views and 231 test cases in your browser. The public analyzer maps your own images in the browser. The original seven field views and the close-up example show saved predictions.

Research prototype · v1.0 Detail Edition · Konlavach Mengsuwan  
**[Materials and Methods](docs/materials-and-methods.md)** · **[Results and Discussion](docs/results-and-discussion.md)** · [Counting guide](docs/methods.md) · [Training guide](docs/training.md) · [Reproduce the results](analysis/README.md) · [Banner credits](docs/rights.md)

## Bring your own field photo

1. **[Open the analyzer](https://konlavachmengsuwan.github.io/Field-Scout-Pro/analyze.html)** and select a mode. Choose **Green cover** for any crop, **Sugar beet & weeds** for beet rows, or **Maize & weeds** for close overhead maize images.
2. Select **Open field photo** or drop a photo onto the example. Your photo stays on your device. Each crop model loads automatically in your browser, with no separate kit or account.
3. Switch between the original and the predicted mask. Check the visible cover estimates and save an overlay, a color mask or a CSV.

The two compact networks were trained from scratch. On 771 PhenoBench validation photos, pixel overlap (IoU) was **94.4% for sugar beet** and **64.8% for weeds**. On 26 WeedsGalore test images it was **58.3% for maize** and **65.6% for weeds**. These measurements concern pixel classes, not plant counts. The maize test comes from one drone survey field. Phone camera performance is unknown. The beet model is for noncommercial evaluation. [Training, measurements and terms](scout/README.md).

## Research question for the full v1.0 kit

A small weed can disappear when a field photo is resized. Two potato plants can look like one canopy. Field Scout Pro takes a second look at those difficult parts of a photograph, then lets a scout inspect the plants, check suggested names and export the results.

**What did the second look change?** On 224 held-out field photos, the Detail scan found **261 of 432 tiny weeds**, up from 200. It also produced **72 more unmatched tiny predictions**. The extra detections give a scout more places to inspect. They also made automatic weed counts less accurate on average.

![The Field Scout Pro interface with seven selectable views, a sugar beet's individual leaves highlighted in the center and plant counts on the right](figures/workspace.jpg)

*Figure 1. The offline application on a PhenoBench validation image. The colored leaves belong to one selected sugar beet. The right panel reports model predictions for the whole photo. [Image credits and terms](docs/rights.md).*

## Explore the original seven views

1. **[Open the live demo](https://konlavachmengsuwan.github.io/Field-Scout-Pro/)** and drag the divider across the sugar beet row. Switch between plant detection, leaf masks and the other field views. Select **Weed close-up** for an individual plant.
2. **[Check the counts](https://konlavachmengsuwan.github.io/Field-Scout-Pro/#evidence)** and compare photos **088** and **197**. Look at how many potato suggestions matched the labels. A closer count can still include incorrect detections.
3. **[Run all seven views on your own photos](https://konlavachmengsuwan.github.io/Field-Scout-Pro/#load)** if you have the separate v1.0 Training folder. In desktop Chrome or Edge, choose **Choose local model kit** and select `Field-Scout-Detail-Models-and-Tests.zip`. After verification, choose **Open Field Scout Pro → Open photos**. The browser processes your files on your device.

For offline use, extract the [project ZIP](https://github.com/KonlavachMengsuwan/Field-Scout-Pro/archive/refs/heads/main.zip) and open `index.html` or `guide.html` from the extracted folder.

The public download includes the interactive examples, anonymized measurements, application source, training scripts and analysis code. **The two compact model files are included.** The original 11-model kit and training datasets are separate. The examples and quantitative analysis also work offline. For independently trained compatible models, see the [local build and tensor specifications](app/README.md). [Why the original kit is separate](docs/rights.md).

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

We compared two versions of Field Scout Pro on the same CropAndWeed photographs to determine whether additional high-resolution scans improved weed localization and crop counting. The primary panel comprised 224 photographs from 58 recording sessions. We expanded the panel to 231 photographs for potato identification, including scenes without potatoes so that false suggestions contributed to precision.

We fine-tuned two YOLO11n-seg models using overlapping image regions and simulated potato groups. We selected operating thresholds on 204 validation photographs from separate sessions. In the field comparison, we matched final detections to reference boxes once per plant at intersection over union ≥ 0.50. We estimated uncertainty in paired changes by resampling whole recording sessions 5,000 times. Earlier development used these test panels, which limits conclusions about transfer to new farms.

We evaluated the public photo analyzer separately. Two compact networks estimated crop and weed cover using PhenoBench and WeedsGalore. We compared predicted and labeled pixels and measured the absolute error in visible cover per photograph.

**[Read the full Materials and Methods](docs/materials-and-methods.md)** · [Model training and decision rules](docs/model-specifications.md) · [Read in the browser](https://konlavachmengsuwan.github.io/Field-Scout-Pro/guide.html#materials)

### Field analysis workflow

```mermaid
flowchart TD
    A["Field photograph"] --> B["Whole-scene crop and weed detection"]
    A --> C["Overlapping windows for tiny weeds"]
    A --> D["Potato and neighboring crop checks"]
    B --> E["Merge candidate boxes and masks"]
    C --> E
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

The browser coordinates **11 ONNX models**. Nine YOLO11n-seg models cover plant and leaf tasks at different scales. A refinement model and a multi-output identity model complete the pipeline. The same predictions support several views. Identity scores also help reject conflicting proposals during processing. See the [inference rules](docs/model-specifications.md#d-inference-and-instance-assembly) and [model inventory](app/README.md).

## Results on held-out field photographs

[Full results, figures and study comparisons](docs/results-and-discussion.md) · [Paired uncertainty estimates](docs/results-and-discussion.md#field-detection-and-counts)

The main comparison covers **224 CropAndWeed photos from 58 recording sessions**, with **2,128 labeled weeds** and **1,013 labeled crops**. We matched predicted boxes to reference boxes once within each plant group at intersection over union (IoU) ≥ 0.50. Recall measures the fraction of labels found. Precision measures the fraction of predictions that matched.

| Outcome | Multi-Crop | Detail |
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

The Detail scan helped most with weeds below 30 pixels. It found 61 more labeled weeds in that size group and produced 72 more unmatched tiny predictions. Across all weed sizes, the absolute count error fell on 32 photographs, rose on 60 and stayed the same on 132. A scout looking for missed weeds may benefit from the extra locations. A stand count still requires checking individual plants.

The browser models illustrate a related distinction between finding plants and measuring cover. On 771 sugar beet validation images, the compact network estimated total weed cover more closely than ERFNet and DeepLabV3+ on average, while both reference models located a larger fraction of the weed pixels. An accurate total can hide mistakes in the map.

**[Read Results and Discussion](docs/results-and-discussion.md)** · [Compare with previous studies](docs/results-and-discussion.md#comparison-with-previous-studies) · [View the illustrated article online](https://konlavachmengsuwan.github.io/Field-Scout-Pro/guide.html#results)

## Technical setup and training

### Check the published numbers

From the repository root, use Python 3.10 or later. These checks require no GPU, model files or additional Python packages.

```sh
python analysis/reproduce.py
python -m unittest discover -s analysis
python training/check_records.py
```

The [analysis guide](analysis/README.md) includes the optional NumPy replay of 5,000 paired session resamples. Anonymized counts let readers verify the calculations after box matching. Repeating the original image analysis requires the licensed inputs.

### Run or retrain the models

The browser can build the app directly from a local kit. For the equivalent Python command, replace the path with your copy of the kit and choose a new output file outside this checkout.

```sh
python app/build.py "../Training/Field-Scout-Detail-Models-and-Tests.zip" -o "../Field-Scout-Pro.html"
```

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
- [WeedsGalore](https://github.com/GFZ/weedsgalore) by Celikkan et al., WACV 2025, supplied the maize training images and maize example under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The sugar beet and amaranth illustrations are resized browser captures with original or predicted views. They follow [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) as described in the [image credits, licensing notes and dependency references](docs/rights.md). Those terms apply to the credited illustrations. This project has no blanket software license.
