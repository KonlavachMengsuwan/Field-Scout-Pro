# Materials and Methods

*Field Scout Pro v1.1 · Tiny weed detection, the v1.0 field study and the public browser analyzer*

The [seven-view browser study](../seven/README.md) describes the separate networks trained on WeedsGalore and SoyCotton v3, the additional leaf outlines and the evaluation of parent links. [Leaf matching methods](../seven/association/methods.md) describe the later paired comparison, its validation selection and the supplementary landmarks.

For the [leaf attachment study](../seven/stem/training.md), we marked 251 projected plant junctions and 868 blade outlines in the WeedsGalore spatial partitions. We fitted two networks to the 190 training plants and selected a decoder on 27 validation plants. The [evaluation protocol](../seven/stem/README.md#evaluation-and-selection) required both class-correct parent and leaf mask matches. Each endpoint had to fall within 10% of the longer reference plant dimension, with a minimum tolerance of three pixels.

For [individual leaf segmentation](../seven/detail/README.md#materials-and-methods), we fitted two plant-scale networks on 750 marked blades and evaluated 48 configurations on 221 validation blades. We froze the selected settings before scoring 288 marked leaves. We subsequently trained a separate box-guided plant model on 5,061 training masks and evaluated it with perturbed reference rectangles. A second panel comprised 122 blades on 29 different plants. The [fitting protocol](../seven/detail/training.md) specifies the crop geometry, objectives, perturbations and optimization schedules.

For [automatic separation of overlapping leaves](../seven/crowd/README.md#materials-and-methods), we fitted a plant mask correction network on 4,442 automatic proposals and two blade networks on 878 marked leaves. We evaluated 12 mask correction rules against an unchanged control, then compared 64 leaf configurations. We weighted overlap matches by 0.50 in the validation criterion. We froze the selected configuration before testing on 112 plants in 19 images. A correct leaf required a class-consistent parent and an individual blade, each matched at an intersection over union of at least 0.50. We resampled images in pairs across methods, analyzing the earlier panels separately from the additional plants. The [training protocol](../seven/crowd/training.md) describes crop selection, corruption of predicted masks and optimization.

To evaluate [transfer from manually segmented rosettes](../seven/overlap/training.md), we fine-tuned four networks for 1,200 scheduled updates each. Training combined 221 field plants with up to 143 November frames from the University of Edinburgh’s PS-Plant dataset (Scorza et al., 2019). The field-only control received the same update budget. We compared direct transfer, increased boundary supervision and synthetic occlusion. We selected settings on 271 field validation blades and evaluated the frozen model on the existing field test panels. We separately evaluated 78 June frames with supplied plant foreground. For the primary paired comparison we resampled 19 field images, keeping all observations from each image together across panels.

To examine [parent segmentation as a constraint on leaf recovery](../seven/parents/training.md), we fixed the leaf and attachment networks and fitted three models on the 104 WeedsGalore training images. We varied field of view, supervision near plant contacts and correction of incomplete plant masks. We evaluated 40 combinations of field networks, mask correction and grouping rules on validation. Selection emphasized the proportion of overlapping blades with correctly matched plants while constraining losses in mask quality, tiny weed recall and leaf recovery. We froze six configurations for testing. A joint match required one-to-one pairing of same-class plant masks and then of leaves within the matched plant, each at IoU ≥ 0.50. We resampled whole images in pairs 10,000 times for field outcomes on 26 test images and blade outcomes on the 19 marked images.

[v1.1 study](#v11-tiny-weed-study) · [Data](#image-sources-and-annotations) · [Field models](#plant-and-leaf-analysis) · [Field evaluation](#paired-field-evaluation) · [Browser analysis](#semantic-segmentation-in-the-public-analyzer) · [Reproducibility](#reproducibility-and-data-access) · [Technical supplement](model-specifications.md) · [Results and Discussion](results-and-discussion.md)

## Study design

The v1.1 study asked whether replacing the tiny weed detector could increase the number of labeled weeds found while reducing unmatched detections. We defined a tiny weed by a bounding box with a longer side below 30 pixels in the analyzed image. We trained five candidate systems, chose a model and three review settings on validation photographs, then compared their final plant detections with those of the released v1.0 Detail Edition. We also retuned the original detector as a control for changes to the decision rules.

The earlier v1.0 study examined whether reviewing small image regions at higher resolution improved weed detection and whether a potato detector could distinguish neighboring plants under overlapping canopies. We compared the Multi-Crop and Detail editions on the same photographs. Because the two additional detectors operated together, this comparison estimates their combined effect within the application. We retain this earlier experiment as a separate analysis throughout.

We conducted a separate experiment to estimate visible crop and weed cover on devices without the offline model kit. We trained one semantic segmentation network for sugar beet and another for maize. A third, rule-based method estimated green cover without distinguishing crops from weeds. We evaluated pixel classification separately from plant detection because a mask can yield accurate total cover while merging adjacent plants.

| Analysis | Evaluation material | Unit of measurement |
|---|---|---|
| v1.1 candidate and setting selection | 204 CropAndWeed validation photographs from 53 sessions | Matched and unmatched boxes in complete photographs |
| v1.1 compared with v1.0 Detail | 224 CropAndWeed test photographs from 58 sessions | Weed localization by size, unmatched predictions and count errors |
| Multi-Crop compared with v1.0 Detail | The same 224 test photographs | Matched plant boxes and count error per photograph |
| Earlier potato detection and naming | 231 photographs from 60 sessions, including the 224 above | Individual potatoes, overlapping pairs and first-ranked potato suggestions |
| Sugar beet and weed masks | 771 PhenoBench validation tiles | Class membership at 512 × 512 pixels |
| Maize and weed masks | 26 WeedsGalore test images | Class membership at 600 × 600 pixels |
| Green cover | The same 771 PhenoBench tiles | Binary vegetation at 1,024 × 1,024 pixels |

The photograph was the unit for counting. There was no tracking across images. Recording sessions were the resampling units for the paired comparison. Pixel counts measured projected visible area. We did not convert them to physical leaf area, biomass or plant density per hectare.

## Image sources and annotations

**CropAndWeed.** We used the RGB images, bounding boxes, species labels, semantic masks and available stem coordinates from the [CropAndWeed dataset](https://github.com/cropandweed/cropandweed-dataset) (Steininger et al., 2023). The source collection includes handheld field photography from Austria, as described in the [dataset comparison by Celikkan et al.](https://arxiv.org/abs/2502.13103). We used the CropAndWeed records distributed through Voxel51. All 224 primary evaluation images measured 1,920 × 1,088 pixels.

**PhenoBench.** The [PhenoBench 1.1 release](https://www.phenobench.org/dataset.html) supplied RGB tiles with semantic, plant-instance and leaf-instance annotations. [Weyler et al. (2024)](https://arxiv.org/abs/2306.04557) acquired the sugar beet imagery at Campus Klein-Altendorf, Germany, with a DJI M600 and a Phase One iXM-100 camera at approximately 21 m above the field. The nominal ground sampling distance was 1 mm per pixel before resizing. We included partially visible plants. Following the [authors' label definitions](https://github.com/PRBonn/phenobench/blob/0edc128ef7f67c8c6577554c7d1a2e382e2ea81f/src/phenobench/visualization.py#L26), codes 1 and 3 denoted crop, 2 and 4 denoted weed and 0 denoted background.

**CropAndWeedAndLeaf.** [Martinko et al. (2026)](https://zenodo.org/records/20116408) supplied leaf annotations for individual plants selected from CropAndWeed. The [ReLeaf study](https://arxiv.org/abs/2605.03784) describes the annotation procedure. Because these close-ups share a source collection with the field images, we checked the session assignments across both sources. A single leaf class was sufficient for separating visible leaves within each close-up. The plant's name was predicted separately.

**WeedsGalore.** [Celikkan et al. (2025)](https://arxiv.org/abs/2502.13103) acquired multispectral images of one maize field in Marquardt, Potsdam, Germany, with a DJI Phantom P4 Multispectral at approximately 5 m. We used the red, green and blue bands of the annotated 600 × 600 crops. At a nominal 2.5 mm per pixel, each image spanned approximately 1.5 m per side. The [published partitions](https://github.com/GFZ/weedsgalore) included observations from multiple dates.

### Plant categories

The eight-crop detector grouped source codes 1–6 as maize and 7–12 as sugar beet. The remaining supported crops were pea (13), pumpkin (15), potato (18), sunflower (24), faba bean (27) and soybean (94). These are operational crop groups. For example, pumpkin includes multiple *Cucurbita* species.

The field scorer pooled 57 weed codes (22, 29–39, 41–42, 44–45, 47–52, 54, 56–72, 74–81, 83–89, 91 and 96). Of these, 32 occurred in the primary panel. The separate identification heads ranked only the following 12 taxa, using the [application's nomenclature and class order](../app/labels.json).

| Code | Taxon | Code | Taxon |
|---:|---|---:|---|
| 29 | *Chenopodium hybridum* | 39 | *Sonchus arvensis* |
| 30 | *Fallopia convolvulus* | 66 | *Persicaria maculosa* |
| 32 | *Amaranthus retroflexus* | 71 | *Centaurea cyanus* |
| 33 | *Chenopodium album* | 72 | *Agrostemma githago* |
| 34 | *Datura stramonium* | 77 | *Plantago lanceolata* |
| 38 | *Cirsium arvense* | 89 | *Fallopia dumetorum* |

For field images, the weed classifier required training boxes with a longer side of at least 30 pixels and a shorter side of at least 20 pixels. A small weed could therefore be located without enough evidence for a name. The classifier ranked a fixed set of taxa, so a species absent from that set could still receive a confident but incorrect suggestion.

### Partitioning and sampling

For CropAndWeed, we defined a recording session by the first eight characters of the source filename. The combined full-image manifests contained 2,940 distinct names and recorded image hashes in 635 sessions. The project allocated 2,505 photographs from 522 sessions to training, 204 from 53 sessions to validation and 231 from 60 sessions to testing. No session crossed these partitions in the checked manifests, including the linked close-up and supplementary species records. Individual models used subsets of these pools.

The primary panel combined 93 photographs selected for weed coverage from 19 sessions, 108 crop-rich photographs from 39 other sessions and 23 photographs with overlapping non-soybean crops from 11 sessions already represented. All eligible plants in each selected photograph entered scoring, including plants smaller than those used to select the photographs. The primary panel contained 2,128 weed and 1,013 crop annotations.

Seven additions expanded the panel to 231 photographs. Three maize scenes and one potato scene came from two further sessions. Three potato scenes came from a previously represented session. Seven photographs in the expanded panel contained 19 labeled potatoes across three sessions. Three of these photographs were already in the primary panel.

The project reused evaluation panels across development cycles. Earlier observations helped identify the problems addressed by later models. The comparison consequently estimates changes on a selected internal benchmark. Session separation reduces direct overlap between fitting and testing, but cannot establish performance on independent farms.

## Plant and leaf analysis

### Training and model selection

The v1.0 Detail application used eleven ONNX graphs. Nine were instance segmentation models derived from [Ultralytics YOLO11n-seg](https://docs.ultralytics.com/models/yolo11/). A binary foreground network refined boundaries, and a shared [DINOv2 ViT-S/14](https://arxiv.org/abs/2304.07193) encoder supported four classification outputs. The active graphs depended on the scan settings and the choice of field or close-up analysis. The initial plant checkpoint served as a training precursor and was omitted from the eleven deployed graphs. The v1.1 release replaced one of the nine segmentation models and retained the other ten graphs.

For the initial plant and beet-leaf models, we partitioned the official PhenoBench training set by source frame into 1,242 fitting and 165 validation tiles. We reserved the 772 official validation tiles for the offline project's test partition. We used instance polygons from PhenoBench to learn the original plant and leaf masks. For CropAndWeed, we approximated instances by intersecting the semantic class mask with each labeled rectangle. Later dense-scene models assigned ambiguous same-class pixels using distances to estimated plant centers. These derived masks are susceptible to errors where neighboring canopies merge.

The earlier Multi-Crop system combined whole-scene detection, verification of individual plants, an eight-crop detector and additional passes for crowded crops. Detail introduced two further models. We fine-tuned the weed model on 2,151 windows from 1,237 photographs. We fine-tuned the potato model on 1,088 inputs, including 97 potato originals, 291 enlarged regions, 310 simulated groups and 390 comparison images. The repeated views increased the range of scale and overlap during training. They did not increase the number of independently sampled scenes.

We used [AdamW](https://arxiv.org/abs/1711.05101) and cosine learning-rate decay for both specialists. The weed model ran for 17 epochs with batches of 18 at 608 pixels and an initial learning rate of 0.00065. The potato model ran for 19 epochs with batches of 13 at 768 pixels and an initial rate of 0.00045. We used the trainer's best weed checkpoint and the final potato checkpoint. We selected decision thresholds on the 204 validation images using cached proposals before final mask allocation. Only four validation photographs contained potatoes, all from one session.

The technical supplement details the [earlier model training](model-specifications.md#a-earlier-plant-and-leaf-models), [specialist training](model-specifications.md#b-detail-model-training), [threshold selection](model-specifications.md#c-validation-and-operating-points) and [inference rules](model-specifications.md#d-inference-and-instance-assembly). It also distinguishes a model's training image size from the resolution at which it was applied.

### Inference and outputs

We ran Multi-Crop and v1.0 Detail offline in Chrome through Playwright, with distant-weed detection, crop verification, multi-crop detection and overlap review enabled. Default score thresholds were 0.40 for crops and beet leaves and 0.32 for weeds. The enhanced input cap of 2,048 pixels retained the original size of every primary test image. Both editions examined the scene at a long side of 1,280 pixels for the initial plant pass. Detail additionally evaluated eight overlapping weed windows at 672 pixels per side and reviewed potato proposals at 1,024 pixels across the whole scene and selected windows.

We mapped detections to image coordinates, suppressed duplicates and resolved contested pixels before exporting the final plants. The plant boxes and beet-leaf boxes supported the two detection views. Assigning each pixel a category yielded the semantic view. Adding plant identifiers yielded the panoptic view. Leaf masks received individual identifiers. For hierarchical panoptic segmentation, we associated each leaf with the beet sharing the most pixels, subject to minimum area and 45% leaf overlap. The class-agnostic hierarchy allowed any plant to be the parent. Both used the same beet-leaf model.

A separate model handled individual weed leaves in close-ups. The session-grouped split comprised 285 training plants, including 165 auxiliary plants, and 24 validation and 36 test weeds. The default leaf score threshold in this mode was 0.48. The [seven field views and close-up example](../README.md#seven-views-of-the-same-field) illustrate these outputs. The field comparison below evaluated boxes and counts. Those measurements cannot establish leaf segmentation accuracy, panoptic quality or parent-assignment accuracy.

## v1.1 tiny weed study

### Candidate models and fitting

We reused the [v1.0 sampling protocol](model-specifications.md#native-resolution-weed-windows) to train two-class crop and weed detectors. The 2,151 training windows came from 962 photographs containing tiny weed labels and 275 control photographs. We used 184 windows from 145 validation photographs for checkpoint selection. The subsequent comparison of complete systems used all 204 validation photographs, including images outside this window subset. We kept the potato model and the preceding field models fixed.

| Candidate | Starting point and modification | Training windows or patches | Epochs | Batch size | Learning rate |
|---|---|---:|---:|---:|---:|
| A | YOLO11n-seg retrained from the earlier field checkpoint | 2,151 | 17 | 18 | 0.00065 |
| B | Larger YOLO11s-seg initialized from COCO weights | 2,151 | 17 | 12 | 0.00085 |
| C | A’s starting checkpoint with an added stride-4 prediction level (P2) | 2,151 | 17 | 12 | 0.00065 |
| D | Selected C checkpoint with additional hard negatives | 2,711 | 8 more | 12 | 0.00029 |
| E | D held fixed with a new three-class patch classifier | 25,714 patches | 14 | 256 | 0.002 peak |

For A–D, the learning rates are initial settings. We trained at 608 × 608 pixels using AdamW, seed 993, automatic mixed precision, one warmup epoch and a cosine schedule with a final multiplier of 0.08. Each axis had a flip probability of 0.5. We used rotation up to 19°, translation fraction 0.10, scale gain 0.28 and hue, saturation and value gains of 0.016, 0.42 and 0.30. Mosaic probability was 0.14 for A–C and 0.05 for D. We used separate instance masks with a downsampling factor of four. We exported the trainer’s best validation checkpoint for each detector at a fixed 672 × 672 input size with ONNX opset 17.

**Finer prediction grid.** C retained the original stride-8, 16 and 32 prediction levels. We upsampled the stride-8 feature map twofold, concatenated it with the stride-4 backbone features and projected the result with a 1 × 1 convolution. The added prediction level increased the number of candidate locations from 9,261 to 37,485 per inference window. The prototype masks remained 168 × 168 pixels.

**Training on detector errors.** We applied C to 20,040 windows from the 2,505 training photographs. We screened boxes with weed scores ≥ 0.055 exceeding the crop score, sides of 4–46 pixels and at least three pixels of clearance from each window edge. A background example required zero-valued semantic pixels throughout the box and no intersection with any annotated rectangle. For a crop confusion, a crop rectangle had to cover at least 45% of the proposal and its semantic class at least 22% of the proposal pixels. We excluded conflicting rectangles and other nonzero classes. The procedure relied on existing annotations and could admit unlabeled vegetation.

After suppressing overlapping proposals, we retained 8,328 background and 1,663 crop examples for consideration. For D, we ranked these by weed score and required a score ≥ 0.08. Within each category we selected at most one per photograph and 12 per session. The 420 background and 140 crop selections contributed 560 additional windows from 539 photographs. Each window spanned 474–650 pixels per side. We labeled the other plants in these windows using the original masks, preserving 793 crop and 1,034 weed polygons. A negative example at one location could therefore coexist with real weeds elsewhere in the window.

**Patch verification.** E used all 8,328 background proposals and 3,482 crop and 13,904 weed boxes with supporting semantic labels. Plant boxes had sides of 4–80 pixels. We sampled a centered RGB square with side twice the longer box dimension, subject to a minimum side of 16 pixels, and resized it to 48 × 48 by bilinear interpolation. Seven 3 × 3 convolutional layers used 16, 24, 32, 32, 48, 64 and 80 channels with batch normalization and rectified linear activation. Stride alternated between two and one. A dropout rate of 0.2 preceded the three-class linear output.

We drew 8,192 patches per class per epoch with replacement, doubling the sampling weight of plant boxes measuring at most 46 pixels on their longer side. We augmented geometry and color and minimized cross-entropy using AdamW, weight decay 0.001 and a one-cycle schedule. At inference we added the classifier’s weighted weed log odds to the detector’s weed log odds after duplicate suppression. We clipped the classifier score to [0.05, 0.95] before conversion. Balanced sampling limits interpretation of this score as a field probability.

### Whole-image calibration

We recorded the shared upstream detections and masks in offline Chrome. Each candidate detector processed the same eight overlapping 608-pixel windows per primary image, resized to 672 pixels. We applied the [existing pairing and mask rules](model-specifications.md#detail-windows-and-final-decisions) with a [new confirmation threshold](../app/v11/detail.js) for weak detections. An existing weed with score below 0.72 required confirmation when both its box and the paired specialist box measured less than 30 pixels. A threshold of zero disabled this extra check. An unpaired specialist proposal could add a weed only if its longer side measured at most 30 pixels and it met the score, area, duplicate and pixel-availability criteria. The inclusive admission limit differs from the strict size cutoff used for scoring.

| Parameter | Values searched |
|---|---|
| Minimum score for a new weed | 0.32, 0.20, 0.26, 0.38, 0.44, 0.50, 0.56, 0.62 |
| Confirmation threshold | 0, 0.15, 0.25, 0.35, 0.45 |
| Minimum area for a new box, pixels² | 225, 144, 289 |
| Fraction moved toward matched coordinates | 1.00, 0.75, multiplied by 0.45 if the specialist score was below 0.24 |
| Classifier log-odds weight for E | 0.25, 0.55, 1.00 |

We evaluated 240 settings each for A–D and for the original v1.0 detector with its weights fixed. We evaluated 720 for E. A sparse calculation counted available mask pixels during the search. We checked sampled settings against full pixel allocation and reran every selected setting with the complete procedure. The original, unchanged v1.0 release supplied the baseline throughout. The separately retuned v1.0 control was ineligible for deployment.

### Selection and review settings

We ranked settings first by their ability to meet both study objectives on validation images. To qualify, a setting could produce no more unmatched weeds across all sizes than v1.0. All-weed F1 could fall by at most 0.2 percentage points and [eligible small-weed recall](#weed-size-and-potato-overlap) by at most one point. The predicted and matched crop totals each had to equal the baseline. Among qualifying settings, tier 3 required more matched tiny references and fewer unmatched tiny predictions. Tier 2 permitted a tie on either or both measures with no deterioration. Other qualifying settings entered tier 1. All remaining settings entered tier 0.

Within the highest available tier, we maximized F<sub>β</sub> = (1 + β²)PR / (β²P + R) with β = 1.25, where P denotes tiny precision and R tiny recall. This weights recall more heavily. Ties favored fewer unmatched tiny predictions, then more matched tiny references, then the original search order. We used this rule within each candidate and across the five finalists. The selected setting became **Standard**. For reporting we used F1, which gives precision and recall equal weight.

Two additional settings used the selected detector and retained the small-weed recall constraint. **Fewer alerts** maximized tiny precision while improving it over Standard, retaining at least 90% of Standard’s tiny matches and reducing both tiny and overall unmatched weed counts. **Wider search** maximized the number of tiny matches above Standard, capping tiny and overall unmatched counts at 115% and 112%, respectively, of the larger corresponding count from Standard and v1.0. We fixed the candidate choices and [all three settings](../app/v11/settings.json) before running the candidate detectors on the primary test photographs. The seven supplementary photographs were excluded from the v1.1 comparison.

| Selected setting | New weed score | Confirmation score | Minimum area for a new box, pixels² |
|---|---:|---:|---:|
| Standard | 0.32 | 0.25 | 225 |
| Fewer alerts | 0.44 | 0.25 | 144 |
| Wider search | 0.26 | 0.15 | 225 |

These are the internal score cutoffs at the default Weeds slider position of 32%. All three settings used the full coordinate adjustment for a specialist score ≥ 0.24. Changing settings reused the same network predictions.

## Paired field evaluation

### Matching protocol

We evaluated the final browser exports against the original annotations. For each normalized reference box, we multiplied the horizontal origin and width by image width and the vertical origin and height by image height. We rounded these four quantities independently before constructing the opposite corner. We excluded 1,024 unsupported annotations in the primary panel, including 1,014 records with code 255, eight with code 40 and one each with codes 95 and 82. The scorer did not remove predictions in those regions. An unmatched detection could therefore correspond to a plant outside the scoring vocabulary.

We matched crops and weeds separately within each photograph. Box intersection over union (IoU) equaled the area shared by the two rectangles divided by the area of their union. We sorted candidate pairs with IoU ≥ 0.50 by decreasing IoU, breaking exact ties by decreasing reference and then prediction index. We accepted a pair only when neither box had already been matched. We pooled counts across photographs before calculating precision and recall.

| Measure | Calculation | Interpretation |
|---|---|---|
| Recall | Matched references / eligible references | Fraction of labeled plants located |
| Precision | Matched predictions / eligible predictions | Fraction of detections supported by labels |
| Mean absolute error (MAE) | Mean of the absolute difference between predicted and labeled counts within each photograph | Typical magnitude of count error in plants per photograph |
| F1 | 2PR / (P + R) | Harmonic mean of pooled precision and recall, distinct from the selection score |
| Paired change | v1.1 Standard minus v1.0 Detail, or Detail minus Multi-Crop for the earlier study | Difference on the same photographs, in percentage points for rates |

For counting, we included every retained detection in the relevant plant group. Missing one plant and adding one false detection yields zero count error on that photograph. We therefore assessed localization and identification alongside MAE. For the v1.1 error analysis, we also matched the remaining unmatched weed predictions against all crop references with the same one-to-one IoU rule. This diagnostic measured spatial coincidence and did not alter weed scores.

### Weed size and potato overlap

We defined size by the longer side of the image-space rectangle. The four disjoint bands were below 30, 30–79, 80–159 and at least 160 pixels. The 432 tiny reference weeds occurred in 93 photographs from 39 sessions. Of these weeds, 56 measured 10–19 pixels and 376 measured 20–29 pixels. There were no reference weeds smaller than 10 pixels. The images containing tiny weeds overlapped only partly with the 93 photographs originally sampled for weed coverage. Box size was an image measurement, with no estimate of camera-to-plant distance.

We matched all weeds before classifying matches by size. Tiny recall used reference size, whereas tiny precision used prediction size. For example, a 31-pixel detection matched to a 29-pixel reference contributes to tiny recall and to precision in the 30–79 band. A separate small-weed analysis required a long side of 30–159 pixels, short side ≥ 20 pixels, aspect ratio ≤ 3 and distance of at least two pixels from every image edge. [Size-specific counts](../data/weed_bands.csv) distinguish the full bands from matches whose two boxes fell in the same band.

A potato was localized if any crop prediction matched its reference box. Correct naming additionally required potato as the first-ranked crop, including suggestions flagged as uncertain. For naming precision we divided correctly named potatoes by all first-ranked potato suggestions across 231 images. Potato count MAE used all potato suggestions and all reference potatoes in the seven potato-positive images.

We classified two reference potatoes as overlapping when their intersection covered at least 10% of the smaller rectangle. The two qualifying photographs contained 13 potatoes, of which seven participated in four qualifying pairs. A plant appearing in multiple pairs contributed once to plant recall. Recovering a pair required distinct detections of its two members. A sensitivity check used 25% overlap in the archived scorer. We treated the potato analysis as descriptive given the small number of positive scenes.

### Uncertainty

We used a paired, stratified cluster bootstrap on the 224 primary photographs. In each of 5,000 replicates, we sampled 19 and 39 recording sessions with replacement from their respective original strata. All photographs of a sampled session, including additional overlap scenes, received the same multiplicity. We applied identical session weights to both editions and recomputed each rate as the ratio of weighted totals. We similarly recomputed mean absolute crop count error by weighting total absolute error and the number of images.

The 2.5th and 97.5th percentiles of the paired changes formed the 95% intervals. The [earlier bootstrap](../analysis/bootstrap.py) and [v1.1 analysis](../analysis/v11.py) used NumPy's `default_rng` with seed 6259 and multinomial session frequencies. For v1.1 we also recalculated weed count MAE, unmatched predictions per photograph and F1 within each draw. These pointwise intervals describe variation among the sampled sessions conditional on the fitted models and settings. They exclude training and selection variability and uncertainty about transfer to other farms. We reported counts for the small potato subset without bootstrap intervals.

## Semantic segmentation in the public analyzer

### Data preparation

We trained each network from scratch with the same initialization seed. Neither network used weights from the offline kit. Both used three output classes in the order background, selected crop and pooled weeds.

- **Sugar beet.** For the [beet model](../scout/make_beet.py), we used all 1,407 official PhenoBench training tiles. We excluded the illustrated beet image from the 772 validation tiles, leaving 771 for evaluation. We reduced RGB data to 512 × 512 pixels by area interpolation and sampled the lower-right semantic label of each nonoverlapping 2 × 2 block. The evaluation included 398 tiles from 15 May, 170 from 26 May and 203 from 5 June, as recorded in the image filenames.
- **Maize.** For the [maize model](../scout/make_maize.py), we retained the official 104 training, 26 validation and 26 test images. The example on the website came from validation. We converted unsigned 16-bit RGB bands to 8 bits by taking the integer part of (value + 128) / 257. We retained background (0) and maize (1) and pooled codes 2–5 as weeds. The test split contained eight, eight, eight and two images from 25 May, 30 May, 6 June and 15 June 2023, respectively.

We checked image identifiers and SHA-256 digests of the prepared RGB arrays within each dataset. No exact duplicates occurred within or across the checked splits. The splits shared acquisition dates. Exact-image checks cannot rule out correlations between nearby plots or repeat observations.

### Network architecture and optimization

Each [encoder–decoder](../scout/train.py) followed the skip-connection design of [U-Net](https://arxiv.org/abs/1505.04597) and contained 388,515 trainable parameters. Six encoder stages used 8, 16, 24, 40, 64 and 80 channels. Each applied two bias-free 3 × 3 convolutions with batch normalization and rectified linear activation. A 2 × 2 max pool preceded each stage after the first. Each decoder stage reduced channels by a 1 × 1 convolution, normalized and activated them, doubled resolution by nearest-neighbor interpolation, concatenated the corresponding encoder features and applied two further 3 × 3 blocks. A 1 × 1 output convolution produced three logits per pixel.

At each epoch, we visited each training image once in random order and drew one uniformly positioned 320 × 320 patch with its corresponding label map. We independently reversed each axis with probability 0.5 per image and transposed the spatial axes with probability 0.5 per batch. For RGB values *x* in [0, 1], we applied a gamma transformation, multiplied by brightness and channel-specific gains, added a common offset and clipped to [0, 1]. For an augmented channel value *u*, the network input was 4 × (*u* − 0.40).

| Training parameter | Sugar beet | Maize |
|---|---:|---:|
| Epochs × minibatches per epoch | 36 × 88 | 150 × 7 |
| Batch size, retaining the final partial batch | 16 | 16 |
| PyTorch and NumPy seed | 5289 | 5289 |
| Gamma range | 0.85–1.15 | 0.65–1.35 |
| Brightness multiplier | 0.88–1.12 | 0.78–1.22 |
| Independent channel multipliers | 0.964–1.036 | 0.948–1.052 |
| Additive offset | −0.035 to +0.035 | −0.035 to +0.035 |

All augmentation factors were drawn uniformly. We minimized weighted cross-entropy plus 0.55 × (1 − mean foreground Dice). The class weights were 0.50, 1.00 and 1.40. For each foreground class, soft Dice equaled (2Σ*pᵢgᵢ* + 1) / (Σ*pᵢ* + Σ*gᵢ* + 1), where *pᵢ* is the softmax probability and *gᵢ* the binary reference at a valid minibatch pixel. We averaged the crop and weed coefficients equally. The code ignored label 255, although prepared targets contained only codes 0–2.

We used fused AdamW with weight decay 0.005. A [one-cycle schedule](https://arxiv.org/abs/1803.09820) controlled the learning rate, rising to 0.003 over the first 9% of steps with cosine annealing and no momentum cycling. Training used CUDA float16 forward passes, float32 loss computation, dynamic loss scaling initialized at 512 and gradient norm clipping at 3. We exported the final scheduled epoch for each model.

### Browser inference and green cover

We [folded batch normalization into convolution weights](../scout/export.py) and stored 387,595 binary16 values per model (775,190 bytes). The [WebAssembly engine](../scout/engine.c) operated on expanded float32 parameters. The [browser runner](../scout/runner.js) preserved aspect ratio, used a long side of 512 pixels for beet or 600 for maize and reflected edge pixels to form a square divisible by 32. The highest logit selected the class. We removed padding before counting pixels. Prepared beet images required no padding and maize images required four pixels per edge. Photos selected in the public interface were processed on the user's device.

For crop-independent [green cover](../scout/green_cover.md), we marked an 8-bit RGB pixel when G ≥ 16 and 2G − R − B ≥ 25. We selected the rule using 210 PhenoBench training tiles, including 120 used in initial exploration. We sorted filenames, shuffled with Python seed 6108 and used the first 210. We compared cutoffs of 20, 22, 23, 24, 25, 26, 27, 28 and 30 with three channel conditions each. All required G ≥ 16. Two additionally required G > B and either 10G ≥ 8R or 10G ≥ 9R. We retained the combination with the highest pooled training IoU.

### Pixel and cover measurements

We [evaluated the deployed networks](../scout/evaluate.cjs) on prepared RGB arrays through the same WebAssembly engine used online. We evaluated the [fixed green rule](../scout/green_cover.py) separately on the 771 original 1,024 × 1,024 tiles, treating all four vegetation codes as foreground. The three analyses included 202,113,024 beet-model pixels, 9,360,000 maize-model pixels and 808,452,096 green-rule pixels. Browser image decoding and resizing can differ from the evaluation preprocessing.

For each class, we pooled true-positive (TP), false-positive (FP) and false-negative (FN) pixels over the evaluation split. IoU equaled TP / (TP + FP + FN), precision equaled TP / (TP + FP) and recall equaled TP / (TP + FN). For green cover we also computed the unweighted mean of individual image IoUs. Pooled IoU gives greater weight to images with a larger foreground union.

Cover was 100 times the class pixel count divided by the unpadded image pixel count. We reported mean absolute and signed differences between predicted and reference cover in percentage points, with positive signed error indicating overestimation. The image grids were constant within each evaluation, so the pooled difference in class proportions equaled the mean signed difference per photograph. The [pixel results](../scout/README.md#how-well-did-it-work) concern different crops, resolutions and label sets. They do not measure the detection of individual plants.

## Additional analyses for Results and Discussion

We examined signed count error and the number of photographs with lower, unchanged or higher absolute count error after the Detail scan. For the exploratory intervals on weed F1, MAE and signed error, we applied the same paired session weights as in the original comparison. For overall crop identification we matched all reference and predicted plants jointly at box IoU ≥ 0.50, then examined the first-ranked name of each crop prediction. The potato-specific analysis retained its original crop-only matching protocol.

We compared browser masks with [the PhenoBench authors' released validation predictions](https://github.com/PRBonn/phenobench-baselines#predictions). We checked image identifiers, removed the same demonstration tile and used a common 512 × 512 grid for the three-class task. For the separate native-resolution analysis, crop and weed predictions were pooled as vegetation. For maize, we restricted the literature comparison to three-class RGB results on the same WeedsGalore test split. The [analysis instructions](../analysis/README.md#results-and-discussion) give the scoring and example-selection procedures.

## Reproducibility and data access

The reference environment used an NVIDIA GeForce RTX 4070 SUPER, Python 3.12, PyTorch 2.8.0 with CUDA 12.8, NumPy 1.26.4 and OpenCV 4.11.0. Offline model preparation used Ultralytics 8.3.228 and ONNX 1.17.0. The offline application used ONNX Runtime Web 1.17.3 with single-threaded WebAssembly SIMD. Evaluation used Node.js 24.15 and Playwright 1.62.1 for browser automation. Some training operations permitted nondeterminism.

| Reproduction step | Materials and scope |
|---|---|
| Recompute v1.1 outcomes | [Anonymized paired counts](../data/v11/paired.csv), [data dictionary](../data/v11/README.md), [analysis script](../analysis/v11.py) and [summary](../data/v11/summary.json). The [interactive comparison](https://konlavachmengsuwan.github.io/Field-Scout-Pro/#study) displays results from this study. |
| Recompute earlier paired estimates and intervals | [Anonymized counts](../data/paired_counts.csv), [data dictionary and commands](../analysis/README.md) and [intervals](../data/session_intervals.json). These calculations start after box matching. |
| Check specialist training | [v1.1 candidate logs and replay commands](../training/v11/README.md), [v1.0 records and tests](../training/README.md) and [training procedure](training.md). Full replay requires the separate v1.0 archives, authorized data and the starting checkpoint for B. |
| Recreate field inference and scoring | [Offline build instructions](../app/README.md), [v1.0 asset hashes](../app/assets.json) and [v1.1 detector hash](../app/v11/detector.json). The original scorer and protocol are in `work/detail/eval/` inside the Detail kit. |
| Rebuild the public models | [Preparation, training, export and evaluation commands](../scout/README.md#training-and-verification), [beet measurements](../scout/beet-metrics.json), [maize measurements](../scout/maize-metrics.json) and [green measurements](../scout/green_cover.json). |

For the earlier v1.0 documentation audit, we rescored the saved exports of Multi-Crop and Detail against the original annotations and reproduced the archived evaluation summaries. We also rebuilt the browser evaluation arrays, re-exported both compact checkpoints, compared the exported files byte for byte with the deployed parameters and reproduced all three pixel evaluations. That audit used existing fitted weights. For v1.1 we trained the candidate systems described above and verified the v1.0 replay against archived detections before comparing versions. No prospective field trial was conducted.

The public repository includes the two compact parameter files, application source, selected training records and aggregate evaluation material. The original datasets must be obtained from their providers. The complete offline model kit is separate from the public download. See the [credits and terms for each source](rights.md) and [field results](../README.md#results-on-held-out-field-photographs).

## References

1. Steininger, D., Trondl, A., Croonen, G., Simon, J., & Widhalm, V. (2023). [The CropAndWeed Dataset: A Multi-Modal Learning Approach for Efficient Crop and Weed Manipulation](https://github.com/cropandweed/cropandweed-dataset). *IEEE/CVF Winter Conference on Applications of Computer Vision*, 3729–3738.
2. Weyler, J., Magistri, F., Marks, E., Chong, Y. L., Sodano, M., Roggiolani, G., Chebrolu, N., Stachniss, C., & Behley, J. (2024). [PhenoBench — A Large Dataset and Benchmarks for Semantic Image Interpretation in the Agricultural Domain](https://arxiv.org/abs/2306.04557). *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 46(12), 9583–9594.
3. Martinko, R., Steininger, D., Trondl, A., & Simon, J. (2026). [CropAndWeedAndLeaf, version 1.0](https://zenodo.org/records/20116408). AIT Austrian Institute of Technology. DOI 10.5281/zenodo.20116408. See also [ReLeaf](https://arxiv.org/abs/2605.03784).
4. Celikkan, E., Kunzmann, T., Yeskaliyev, Y., Itzerott, S., Klein, N., & Herold, M. (2025). [WeedsGalore: A Multispectral and Multitemporal UAV-based Dataset for Crop and Weed Segmentation in Agricultural Maize Fields](https://arxiv.org/abs/2502.13103). *IEEE/CVF Winter Conference on Applications of Computer Vision*.
5. Ultralytics. [YOLO11 models and tasks](https://docs.ultralytics.com/models/yolo11/). The archived training environment used version 8.3.228.
6. Oquab, M., et al. (2023). [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193). arXiv:2304.07193.
7. Ronneberger, O., Fischer, P., & Brox, T. (2015). [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597). *MICCAI*.
8. Loshchilov, I., & Hutter, F. (2019). [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). *International Conference on Learning Representations*.
9. Smith, L. N. (2018). [A disciplined approach to neural network hyper-parameters](https://arxiv.org/abs/1803.09820). arXiv:1803.09820.

[Back to the study design](#study-design) · [Model training and decision rules](model-specifications.md) · [Project overview](../README.md)
