# Model specifications and decision rules

*Technical supplement to [Materials and Methods](materials-and-methods.md) for Field Scout Pro v1.1 and v1.0 Detail Edition.*

[v1.1 tiny weed review](#e-v11-tiny-weed-review) · [Earlier models](#a-earlier-plant-and-leaf-models) · [Detail training](#b-detail-model-training) · [Validation](#c-validation-and-operating-points) · [Inference](#d-inference-and-instance-assembly) · [Public browser models](materials-and-methods.md#semantic-segmentation-in-the-public-analyzer)

This supplement describes how the offline models were trained and how their outputs became a single plant inventory. Training counts refer to model inputs before online augmentation. A photograph can contribute to several stages or provide multiple training regions, so counts across tables cannot be added to estimate the number of unique field observations. The [runtime inventory](../app/README.md#model-compatibility) lists the eleven exported graphs.

Sections A–D describe the original pipeline. Section E identifies the changes in v1.1. The public photo analyzer has its own models and evaluation.

## A. Earlier plant and leaf models

Two models were initialized from `yolo11n-seg.pt`. One delineated plants and distinguished sugar beet from weeds. The other delineated individual sugar beet leaves. The `field` model reused the plant training and validation tiles at a larger input size. The original plant model served as an intermediate checkpoint for subsequent field models.

### Image partitions and instance labels

The official PhenoBench training set supplied 1,242 training tiles from 18 source frames and 165 validation tiles from three additional frames. The 772 official validation tiles formed the project test set. Each tile measured 1,024 × 1,024 px. Source-frame keys were disjoint across partitions.

For each plant instance, semantic codes 1 and 3 mapped to sugar beet and codes 2 and 4 to weed. Leaf instances shared a single class. The conversion retained external contours with area above 1.5 px², simplified them with a tolerance of 0.82 px and joined disconnected visible fragments of each instance by traversing the shortest bridge in both directions. Training labels comprised 17,624 plant polygons and 61,802 leaf polygons. Validation yielded 2,316 and 9,136 polygons, respectively.

For close-up leaf segmentation, a mixed-integer program partitioned CropAndWeedAndLeaf by acquisition session, reserving two validation plants and three test plants per weed species across 12 species. The training set contained 120 weeds and 165 auxiliary plants from 136 sessions. Each of 11 additional source classes supplied 15 auxiliary plants. All leaf polygons received the same class. Training, validation and test images contained 2,501, 186 and 334 annotated leaves, respectively.

See `pro/manifest.csv`, `pro/label_counts.csv` and `weeds/split.csv` alongside `stage_pro.py`, `labels_pro.py` and `weeds/split.py`.

### Weak supervision and overlapping plants

CropAndWeed provided species labels, boxes and semantic masks. Approximate instance masks were obtained by retaining same-label pixels within each box. This construction can attribute neighboring plants of the same species to one instance. The conversion retained up to 12 external contours of at least 4 px² per box, simplified them at 1.1 px tolerance and connected fragments. Minimum box widths and heights were 6 px for `distance` and 5 px for the subsequent crop models.

The `distance` model retained beet and pooled weed targets. The next three models distinguished maize, sugar beet, pea, pumpkin, potato, sunflower, faba bean, soybean and pooled weeds. Source IDs 1–6 were combined for maize and 7–12 for sugar beet. The four stages also reused selected PhenoBench training tiles to retain examples of beet and weed morphology.

| Stage | Original training images | Additional training views | Total training inputs | Validation images |
|---|---|---|---:|---:|
| `distance` | 477 CropAndWeed + 164 PhenoBench | None | 641 | 61 |
| `multicrop` | 1,597 CropAndWeed + 58 PhenoBench | None | 1,655 | 145 |
| `overlap` | 553 dense scenes + 303 controls + 58 PhenoBench | 425 enlarged regions | 1,339 | 145 |
| `multi` | 537 dense scenes + 1,185 other frames + 58 PhenoBench | 402 enlarged regions + 584 synthetic pairs | 2,766 | 145 |

Counts precede online augmentation. The final three stages shared the same 145 CropAndWeed validation frames. Repeated images across stages and views derived from a common frame are statistically dependent.

A crop qualified as overlapping if its box shared at least 10% of the smaller box's area with another crop box. In dense training scenes, ambiguous pixels shared by same-label boxes were assigned by minimizing squared distance to plant center divided by the square root of box area. The center combined a valid annotated stem location (60%) and box center (40%), falling back to the box center when needed. For overlapping plants with a longer side below 300 px, square training regions were sampled at 680–1,050 px and capped by the shorter image dimension. For `multi`, additional pairs were generated by horizontally reflecting a plant from the same frame, scaling its brightness by 0.86–1.12 and blending its edges. The pasted mask occluded the underlying labels. These pairs covered all seven non-soybean crop groups.

The relevant records are `distance/{frames.csv,stage.py,data-summary.json}`, `cropcount/stage_crops.py`, `overlap/{source.py,stage_dense.py}`, `multi/stage_multi.py` and the `summary.json` files in the last three directories.

### Instance segmentation optimization

All eight runs used Ultralytics 8.3.228, AdamW, automatic mixed precision and a cosine learning-rate schedule. Momentum and nominal weight decay were 0.937 and 0.0005. Box, classification and distribution focal loss gains were 7.5, 0.5 and 1.5. Deterministic execution was disabled. The trainer retained its best validation checkpoint. Each selected epoch below was identified by uniquely matching the checkpoint's eight validation metrics and four validation losses to its training log.

| Model | Initial weights | Train/export side (px) | Batch | Completed/selected epoch | Initial LR | Final LR fraction | Warmup epochs | Seed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `plant` | YOLO11n-seg | 640/704 | 20 | 22/22 | 0.0014 | 0.04 | 2 | 42 |
| `leaf` | YOLO11n-seg | 640/704 | 16 | 24/24 | 0.0014 | 0.04 | 2 | 42 |
| `field` | `plant` | 960/960 | 10 | 12/9 | 0.00048 | 0.05 | 1 | 177 |
| `close` | `leaf` | 352/352 | 16 | 48/46 | 0.00085 | 0.05 | 2 | 177 |
| `distance` | `field` | 960/1,280 | 10 | 18/18 | 0.00065 | 0.075 | 1 | 223 |
| `multicrop` | `distance` | 832/1,024 | 12 | 22/22 | 0.00135 | 0.065 | 1.5 | 491 |
| `overlap` | `multicrop` | 896/1,280 | 10 | 14/13 | 0.00045 | 0.08 | 1 | 964 |
| `multi` | `overlap` | 960/1,216 | 9 | 13/8 | 0.00038 | 0.08 | 1 | 5173 |

Horizontal and vertical flip probabilities were each 0.5. The translation fraction was 0.1. The warm-up bias learning rate was 0.1 for `plant` and `leaf` and 0.001 thereafter. LR denotes learning rate. Mask downsampling was fourfold except for `close` (twofold). The two overlap models used separate instance masks (`overlap_mask=False`). Exports used fixed square inputs and ONNX opset 17.

| Model | Mosaic probability | Final epochs without mosaic | Rotation limit | Scale | Hue/saturation/value | Patience |
|---|---:|---:|---:|---:|---|---:|
| `plant` | 0.45 | 4 | 18° | 0.30 | 0.012/0.40/0.32 | 8 |
| `leaf` | 0.30 | 4 | 18° | 0.30 | 0.012/0.40/0.32 | 8 |
| `field` | 0.25 | 3 | 15° | 0.30 | 0.017/0.42/0.33 | 7 |
| `close` | 0.12 | 8 | 40° | 0.30 | 0.017/0.42/0.33 | 12 |
| `distance` | 0.34 | 4 | 19° | 0.35 | 0.015/0.40/0.30 | 7 |
| `multicrop` | 0.50 | 5 | 22° | 0.42 | 0.015/0.40/0.30 | 8 |
| `overlap` | 0.12 | 0 | 16° | 0.28 | 0.015/0.40/0.30 | 14 |
| `multi` | 0.08 | 0 | 18° | 0.33 | 0.015/0.40/0.30 | 14 |

### Binary foreground refinement

A U-Net variant with additive skips and bilinear upsampling treated all positive PhenoBench semantic codes as foreground. The five encoder widths were 8, 16, 24, 32 and 48 channels. Training used batches of 16 random 256 × 256 patches with flips, transposition and intensity and color perturbations. The loss combined binary cross-entropy with positive weight 2 and half the soft Dice loss. Training used seed 42 and AdamW with weight decay 0.0001, a 150-step warmup to 0.003 and cosine decay to 3% of peak over 4,000 total updates. Every 500 steps, foreground intersection over union was measured on the 165 full validation tiles at probability thresholds from 0.01 to 0.99 in 0.01 increments. The best validation IoU occurred at step 4,000 with a probability threshold of 0.72. The exported graph returned one 1,024 × 1,024 logit map. See `refine_pro.py`, `pro/trained/refine.pt` and `pro/trained/refine.csv`.

### Species recognition and crop verification

A frozen DINOv2 ViT-S/14 encoder received 224 × 224 RGB inputs scaled to [0, 1] and normalized by channel means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). The encoder used 12 transformer blocks, six attention heads and 14 × 14 patches. The descriptor concatenated four class tokens from the final four transformer blocks and the mean of the last block's patch tokens, yielding five groups of 384 features. Linear heads used training-set centering, groupwise L2 normalization and feature weighting.

| Task | Training/validation plants | Views (train/validation) | Fit seed | L-BFGS iteration limit | Selected L2 penalty | Temperature |
|---|---:|---:|---:|---:|---|---|
| 12 weed species, close-up | 1,285/189 | 8/1 | 127 | 80 | 0.00001 | 1.42 |
| 12 weed species, field | 3,195/428 | 8/3 | 427 | 70 | 0.00001 | 1.22 |
| Five-group verification | 11,964/2,187 | 6/2 | 785 | 64 | 3e−6, 3e−6, 3e−5 | 0.88, 0.94, 0.72 |
| Eight crop groups | 5,714/433 | 8/3 | 337 | 80 | 3e−6 | 1.108 then 1.008 |

The close-up training set combined 120 annotated weed plants with 1,165 isolated CropAndWeed regions. Field training combined the same 120 plants with 3,075 regions from 477 CropAndWeed photographs. Field weed boxes required short and long sides of at least 20 and 30 px, respectively. Species accuracy below 30 px therefore remains unestablished.

Verification combined CropAndWeed and PhenoBench regions in five groups comprising weed, beet, maize, sunflower and other crop. Its minimum sides were 14 and 25 px, with up to 12 training regions per class per image. Crop identity training required sides of at least 14 and 24 px and included 289 PhenoBench beets. Its validation set contained only CropAndWeed regions. The three field tasks used an 8% margin, with selected training views receiving box jitter, downsampling, blur, rotation, reflection or color changes.

L-BFGS (learning rate 1, strong Wolfe line search) minimized weighted cross-entropy with an L2 penalty on linear weights for each of 16 configurations per task. Validation negative log likelihood determined temperature. Close-up selection combined macro-F1, overall accuracy and accuracy on the leaf subset with weights of 0.60, 0.25 and 0.15. Field selection weighted overall macro-F1 and accuracy by 0.25 and 0.20 and their counterparts for plants below 160 px on the longer side by 0.15 and 0.40. The selected field model excluded close-up logits.

Verification weighted weed, crop and small-weed recall and mean five-class recall by 0.30, 0.30, 0.20 and 0.20. Crop identification weighted accuracy, macro-F1, mean class recall and top-three accuracy by 0.30, 0.35, 0.25 and 0.10. Both crop tasks subtracted 0.035 times validation negative log likelihood. Verification averaged three calibrated logit vectors. Crop identification retained one head and applied a second temperature adjustment. The close-up model used only the final class token. The field model weighted that token and pooled patches equally. Both crop tasks used relative group weights (0.4, 0.4, 0.6, 0.8, 1.4). The shared ONNX export stored large matrices as signed 8-bit constants and other large tensors at half precision for float32 computation.

### Archive guide

Paths in this section are relative to `work/` within the original v1.0 archives. `Training/Additional models and sources.zip` and `Training/Field-Scout-Detail-Models-and-Tests.zip` contain complementary scripts, manifests, checkpoints and CSV logs. The corresponding YAML configurations are in `Previous releases/Training records.zip`. Segmentation training used `train_pro.py` and the `train.py` files under `weeds/`, `distance/`, `cropcount/`, `overlap/` and `multi/`. For run records, see the corresponding `trained/` directories and `pro/trained/`.

Identity records include `species/{encoder.py,features.py,fit.py,validation.json}`, `distance/id/{field_features.py,fit_field.py,field-validation.json}`, `balanced/{extract.py,fit_crop.py,fit.json}` and `cropid/{cropdata.py,fit_identity.py,fit.json,export_identity.py}`.

## B. Detail model training

### Native-resolution weed windows

We generated examples from the eligible [source manifests](../training/detail/sources.py) before any square resizing. The [window sampler](../training/detail/stage_tiny.py) shuffled weed annotations with a longer side below 30 pixels and chose up to three targets per training frame or two per validation frame. Selected upper-left box corners had to be more than 390 pixels apart. Window sides were sampled uniformly from the integers 428–712 for training and fixed at 592 for validation, subject to the image dimensions. The target center fell between 15% and 85% of each side before boundary correction. The sampler used seed 919 and a separate generator keyed by source filename.

We sampled 275 training frames without a tiny weed label and drew one random window per frame. Validation frames without tiny weed labels also contributed one random window each. For every intersecting supported plant, we clipped the box to the window, required both clipped sides to be at least four pixels and extracted the corresponding semantic pixels. We pooled the polygons into crop and weed classes. A control window could therefore contain larger plants.

| Split | Source frames | Frames with tiny labels | Windows | Crop polygons | Weed polygons | Weed polygons from tiny boxes |
|---|---:|---:|---:|---:|---:|---:|
| Training | 1,237 | 962 | 2,151 | 2,360 | 9,162 | 3,762 |
| Validation | 145 | 63 | 184 | 162 | 597 | 185 |

The [sampling record](../training/records/tiny-summary.json) distinguishes source annotations from polygons that survived cropping. For example, the 962 positive training frames contained 4,511 tiny annotations. A plant could be omitted, clipped or represented in several windows.

### Potato enrichment and simulated overlap

The [potato sampler](../training/detail/stage_potato.py) kept the eight crop groups and a pooled weed class. We extracted class-specific pixels in boxes at least five pixels wide and high, resolving shared crop pixels as in section A. We retained 97 potato photographs and sampled 155 frames without supported crops and 235 with other crops (seed 582107). The latter two subsets supplied realistic background and potential confounders. Source-specific randomization used the filename.

| Training material | Views | Potato polygons | Other crop polygons | Weed polygons |
|---|---:|---:|---:|---:|
| Potato field originals | 97 | 343 | 8 | 213 |
| Three target-centered windows per original | 291 | 624 | 8 | 151 |
| Backgrounds without supported crops | 155 | 0 | 0 | 1,822 |
| Two simulated scenes per background | 310 | 1,424 | 0 | 1,396 |
| Other crop originals | 235 | 0 | 1,301 | 1,754 |
| **Training total** | **1,088** | **2,391** | **1,317** | **5,336** |
| Validation originals | 145 | 7 | 426 | 1,398 |

For each zoom view we took the larger of a random side of 435–1,000 pixels and 1.3–2.0 times the target's longer side, truncated to an integer and capped by the frame. The target center lay in the middle half of each axis before clipping. Donors for copy and paste required a two-pixel image margin, a short side of at least 32 pixels and mask occupancy of at least 27% of the box.

We drew square background regions of 560–985 pixels. A nominal plant size (longer side) of 55, 75, 90, 120, 155, 190 or 224 pixels defined a horizontal or vertical group of three attempted placements, with a second group for sizes below 145. Adjacent centers were separated by 0.63 times the nominal size before jitter of up to 0.12 times that size on each axis. We transformed donors by random reflection, quarter turns, scale variation (0.73–1.18 times the nominal size, enlargement capped at 1.9×) and brightness gain (0.78–1.15). We discarded placements outside the image and any patch whose short side fell below 12 pixels after resizing. A 5 × 5 Gaussian kernel (σ = 0.72) softened image boundaries. Binary pasted masks removed occluded pixels from earlier instances. Both specialist pipelines saved JPEGs at quality 97. [Staging counts](../training/records/potato-summary.json) include repeated and synthetic instances.

### Fine-tuning and export

| Setting | Tiny weed model | Potato model |
|---|---:|---:|
| Initial checkpoint | `distance.pt` | `multi.pt` |
| Training / inference side (pixels) | 608 / 672 | 768 / 1,024 |
| Epochs / batch size | 17 / 18 | 19 / 13 |
| Initial learning rate | 0.00065 | 0.00045 |
| Seed | 993 | 865 |
| Weights exported | Trainer's best | Final epoch |
| Training log | [Tiny weed](../training/records/tiny.csv) | [Potato](../training/records/potato.csv) |

Both runs used AdamW with the momentum argument set to 0.937, nominal weight decay 0.0005, nominal batch size 64, one warm-up epoch, warm-up momentum 0.8, initial bias learning rate 0.001 and cosine decay with a final learning-rate factor of 0.08. The box, classification and distribution focal loss gains were 7.5, 0.5 and 1.5. We used automatic mixed precision, two loader workers, RAM caching and patience of 17 epochs. Mask downsampling was fourfold with `overlap_mask=False`.

Training included mosaic probability 0.14, independent horizontal and vertical flip probabilities of 0.5, rotation up to 19°, translation fraction 0.10, scale gain 0.28 and hue, saturation and value gains of 0.016, 0.42 and 0.30. The [release script](../training/detail/train.py) sets `close_mosaic=0`. The recorded tiny run resumed after epoch 14, so its elapsed time restarted at epoch 15. The stored validation metrics and losses uniquely matched epoch 17 for tiny weeds and epoch 19 for potatoes. The script starts a fresh run and permits nondeterminism. We exported fixed-shape ONNX graphs on the CPU at opset 17 without graph simplification or embedded non-maximum suppression.

## C. Validation and operating points

We applied a [sequential grid search](../training/detail/calibrate.cjs) to cached predictions for 204 validation frames. They comprised 61 initial frames, 84 additional crop-rich frames, 57 overlap examples and two further potato frames. These included the 145 validation originals in section B. The validation set contained 1,647 eligible weeds, including 358 tiny weeds and 763 meeting the separate small-weed definition. All nine potato annotations came from four images in one session.

Calibration used a minimum of 17 pixels with a quantized mask value ≥ −3 for each tiny candidate and greedy one-to-one matching at box IoU ≥ 0.50. We matched weeds separately and matched first-ranked potato predictions directly to potato references. This procedure preceded final pixel allocation. In the application evaluation, potato naming was assessed after matching all crops together. The [validation output](../training/records/validation.json) therefore measures candidate selection under a different protocol.

### Weed search

| Parameter | Values examined | Selected |
|---|---|---:|
| New detection cutoff | 0.16, 0.20, 0.24, 0.28, 0.32, 0.36, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75 | 0.32 |
| Minimum score for an unconfirmed tiny weed | 0.32, 0.42, 0.52, 0.62, 0.72, 0.83 | 0.72 |
| Coordinate blending fraction | 0, 0.45, 0.80, 1 | 1 |
| Maximum new box length (pixels) | 30, 34, 38 | 30 |
| Minimum new box area (pixels²) | 84, 152, 225 | 225 |

For each of 3,024 settings we calculated 0.40 × tiny recall + 0.30 × tiny precision + 0.30 × overall weed F1. We subtracted weighted decreases relative to Multi-Crop in overall weed precision (weight 2), tiny precision (1.5) and small-weed recall (2). Increases incurred no penalty. Rates were fractions and F1 equaled twice the matched count divided by the sum of prediction and reference counts. Minimum scores of 0.72 and 0.83 tied at the optimum. The first in grid order was retained.

### Potato search

| Parameter | Values examined | Selected |
|---|---|---:|
| Group cutoff | 0.19, 0.25, 0.31, 0.38, 0.45, 0.51 | 0.31 |
| Isolated cutoff | 0.50, 0.60, 0.70, 0.80, 0.89 | 0.70 |
| Evidence to support a group | 0.25, 0.35, 0.45, 0.55 | 0.35 |
| Minimum raw detector score | 0.13, 0.20, 0.27 | 0.20 |
| Coordinate blending fraction | 0, 0.5, 1 | 0.5 |

With weed parameters fixed, we scored 1,080 potato settings. Each potato match contributed 2 points, each matched overlapping potato an additional 1.5 and each weed match 0.35. We subtracted 2 per unmatched potato suggestion and 0.72 times the sum of absolute potato count errors across photographs. A further penalty favored parameter values near (0.31, 0.70, 0.35, 0.20, 0.50). It was the sum of absolute deviations in table order, weighted by (0.6, 0.9, 0.4, 0.4, 0.2). The preferred tuple also maximized the penalized score. These weights encode design choices. The limited potato sample gives little information about threshold stability.

## D. Inference and instance assembly

The following rules describe v1.0 at the [released settings](../app/settings.json). All distances and areas refer to image pixels after any long-edge cap unless a network grid is specified. We use **IoU** for intersection area divided by union area and **coverage** for intersection area divided by the smaller area. Coverage here compares two objects. The cover estimates in the public analyzer use the whole image as denominator.

### Inputs, proposals and masks

The [image loader](../app/ui.js) limited the long side to 2,048 pixels for enhanced field analysis and 1,280 for the standard mode. A full enhanced scan used `distance` (1,280) in place of `field` (960). For the [network inputs](../app/browser.js) we preserved aspect ratio, bilinearly interpolated RGB at pixel centers, rounded to the nearest byte, centered the image on a square filled with 114 and divided by 255. Inputs were float32 in batch, channel, height, width order. Identity patches were resized directly to 224 × 224.

[Decoding](../app/core.js) retained positive-area proposals scoring at least 0.08. For nine-class models only proposals whose best crop score equaled or exceeded the weed score were eligible. Greedy non-maximum suppression in descending score order removed boxes above the following IoU cutoffs, irrespective of label.

| Model use | IoU cutoff | Maximum retained per pass |
|---|---:|---:|
| Crop and weed, including tiny windows | 0.55 | 300 |
| Beet or close-up leaves | 0.60 | 500 |
| Eight-crop detector, ordinary pass | 0.53 | 500 |
| Dense, two-view or potato pass | 0.74 | 500 |

We combined 32 quarter-resolution mask prototypes linearly using the proposal coefficients and sampled the result bilinearly within its image rectangle. We stored logits as signed integers after multiplication by 16, rounding and clipping to [−127, 127]. For dense proposals with box IoU ≥ 0.32, we discarded the lower-ranked mask if positive-mask IoU exceeded 0.50 or positive-mask coverage exceeded 0.83. Positive support here required a quantized value ≥ −3.

For ordinary plant and beet-leaf proposals, let *z* denote the stored mask value divided by 16 and *f* the similarly quantized foreground logit. We retained pixels for which *z* + clip(*w* × (*f* − 0.944), −*L*, *L*) ≥ *b*. The parameter triples (*w*, *L*, *b*) were (1.25, 4, −0.5) for plants and (1.6, 6, 0) for leaves. Crop specialists used the fixed −3/16 cutoff without foreground adjustment. Close-up leaves used zero without adjustment.

For competing masks, each pixel went to the candidate with the largest integer part of 10,000 × score × sigmoid(*z*), with earlier assignments retained on ties. Foreground adjustment affected eligibility only. The minimum visible area was max(2, round(4 × width × height / 704²)), or 17 pixels on the main evaluation frames. Plant and leaf layers competed separately. Some later steps refined the detection rectangle while retaining the original mask, so exported boxes can differ from tight mask bounds.

### Identity checks and crop proposals

We provisionally decoded the base scene at crop and weed thresholds of 0.40 and 0.08. In enhanced mode, the application expanded the resulting rectangles by 8% per side and clipped them to the image. Identification required padded long and short sides of at least 30 and 18 pixels, respectively. Standard mode used 10% and 85 and 47 pixels. A sampled normalized green-channel variance below 0.0005 also suppressed identification.

From the five-way verification softmax, we calculated *p* = 1 − P(weed). A weed proposal changed to crop when *p* reached 0.70 for a box shorter than 160 pixels on its long side or 0.50 for a larger box. A crop changed to weed below 0.20. The preliminary crop grouping required P(beet) ≥ 0.5 × *p* for a beet. The default field cutoffs were 0.40 for crops, 0.32 for weeds and 0.40 for beet leaves. Single-plant weed leaf analysis used 0.48.

The application displayed up to three names. Weed suggestions were flagged for small images, a leading score below 0.60 or a margin below 0.20 over the next class. Crop checks used a leading score of 0.65 and the same margin, with additional warnings for small patches, weak crop evidence or disagreement. For verified crop detector proposals the app added 0.5 × ln(0.02 + *vᵢ* / max(*v*)) to each crop identity logit before softmax, where *v* is the vector of eight detector scores. Without verification the log term alone determined ranking. [Crop fusion code](../app/mix.js) records the fallback and warning rules.

### Resolving neighboring crops

For a detector score *s*, verification used *q* = *s* × [1 − *v*(1 − *p*)], with a fallback of *p* = 0.5. We mapped selected operating points to the common crop slider by multiplying the odds of *q* by the odds of 0.40 divided by the odds of the selected cutoff. This monotone transformation aligned the controls. It did not estimate a probability of correct identification.

1. **Eight-crop pass.** At 1,024 pixels we used *v* = 0.80 and cutoff 0.30. A crop proposal duplicated a base crop at IoU ≥ 0.36 or when coverage exceeded 0.84 and the smaller area exceeded 24% of the larger. The corresponding weed duplicate cutoff was IoU ≥ 0.48. The release required supporting specialist proposals for base crops and preferred accepted specialist detections to duplicates.
2. **Dense pass.** The [overlap model](../app/overlap.js) used 1,280 pixels, minimum raw score 0.115 and *v* = 0.45. Base quality used *v* = 0.80. Local review required a neighboring pair among the base candidates or among dense candidates with quality above 0.18. We defined neighbors by a squared edge-to-edge gap below 0.20 times the smaller area. We paired boxes greedily at IoU ≥ 0.32 or at IoU ≥ 0.18 with coverage above 0.83. The paired mean quality cutoff was 0.19, with a second route for a dense proposal reaching 0.31. Coordinates moved 45% toward the dense box. After fragment checks, unmatched base and dense candidates required quality of 0.56 and 0.31, respectively. New dense proposals with IoU > 0.46 against a weed were excluded. Existing weed pixels stayed fixed during crop competition.
3. **Two-view pass.** The [row model](../app/rows.js) skipped scenes where at least 60% of named crops were soybean. Otherwise we compared an ordinary 1,216-pixel view with a horizontally reflected 960-pixel view centered on a 1,216-pixel canvas. After reversing the reflection, we paired detections at IoU ≥ 0.32, averaged coordinates in proportion to scores and combined scores as 0.62 × maximum + 0.38 × minimum. Unpaired proposals needed 0.14. All merged candidates needed 0.105. Preliminary links at IoU ≥ 0.30 allowed reuse of crop evidence and available names. After excluding soybean suggestions we linked to earlier crops at IoU ≥ 0.37 and moved their coordinates by 40% toward a two-view match or 24.8% toward a single-view match.
4. **Additional crops.** Two-view support equaled *s* × (0.45 + 0.55 × *p*) with missing *p* set to 0.65. A single view incurred a factor of 0.58. A name absent from a nonempty prior list incurred a further factor of 0.73. After duplicate and weed checks, the cutoff was 0.29 near a retained crop and 0.45 elsewhere. Near meant a squared gap below 0.23 times the smaller area. We excluded additions with weed IoU > 0.43 or retained crop IoU ≥ 0.47 and applied a further containment check. We retained unmatched previous crops when their score multiplied by (0.4 + 0.6 × *p*) reached 0.53, they were soybean, or no prior crops matched.

### Detail windows and final decisions

For a window side *d*, minimum overlap *b* and image extent *n* > *d*, we used 1 + ceil((*n* − *d*) / (*d* − *b*)) starts evenly distributed between 0 and *n* − *d*, rounded to pixels. Shorter axes used a single start. We discarded detections with a short side below four pixels or an edge less than three pixels from an internal window boundary. The [window code](../app/browser.js) mapped proposals to a common image grid. The [decision code](../app/detail.js) applied potato review before weed review.

**Potatoes.** The model used a 1,024-pixel input for the full scene and, for long sides above 1,120 pixels, windows of 1,120 with overlap ≥ 156. A further pass used windows of 764 with overlap ≥ 150 if proposals existed or the scene fit within 1,120 pixels. Potato had to be a highest-scoring crop. We grouped proposals at IoU > 0.38, recording support across scales. We required a long side ≥ 20 pixels and computed evidence as raw score + 0.20 × best confirming score from another scale + 0.13 × potato identity score. The latter was zero if potato fell outside the top three. Evidence was capped at 0.995 before slider conversion.

A supporting vote required evidence ≥ 0.35, potato identity ≥ 0.55 and crop support ≥ 0.10. A strong group required at least two existing potato suggestions or at least two votes numbering at least as many as other crop detections scoring above 0.52. One existing potato and one vote sufficed for a weaker group. Proposals retained for matching or addition needed raw score ≥ 0.20 and evidence ≥ 0.31 in a group or ≥ 0.70 in isolation.

We moved an existing potato box halfway toward a matching proposal at most once. New potato detections required potato identity and crop support of at least 0.60 and 0.55 in isolation, 0.45 and 0.10 in a weak group, or 0.12 and 0.09 in a strong group. In a strong group, two existing potatoes, raw score ≥ 0.36 and cross-scale support ≥ 0.16 could substitute for those two checks. A new potato could replace a duplicate weed. A box shorter than 30 pixels needed raw score ≥ 0.55 for such replacement.

**Tiny weeds.** We evaluated 608-pixel windows with overlap ≥ 96 at input side 672, giving eight windows per 1,920 × 1,088 frame. We retained weed boxes up to 46 pixels long and merged duplicates at IoU > 0.28 or coverage > 0.77. For each existing weed shorter than 42 pixels, we selected the best unused match above IoU 0.19. We adopted the matched coordinates when its score reached 0.24 and moved 45% toward them otherwise. An unmatched weed below 30 pixels needed a prior score ≥ 0.72 to survive.

New weeds required score ≥ 0.32, box area ≥ 225 pixels² and length ≤ 30 pixels. This inclusive admission limit differs from the strict evaluation cutoff of < 30 pixels. New weeds received no automatic name. The duplicate thresholds were IoU ≥ 0.21 for new weeds, ≥ 0.36 for matching potato proposals to crops and ≥ 0.34 for potato replacement of weeds. Each also included IoU ≥ 0.14 with coverage > 0.75.

**Visible support and leaf links.** For both specialists, positive support required a quantized mask value ≥ −3. Potato proposals could initially claim pixels of duplicate weeds marked for removal. After remapping the surviving instances, each new mask required the minimum visible pixel area and an unclaimed fraction of at least 29% for potatoes or 52% for weeds. Surviving plants kept their pixels. We assigned each leaf to the eligible parent with the greatest pixel intersection if this covered at least 45% of the leaf and met the area minimum. We clipped assigned leaves to their parent and retained unassigned leaves with parent ID zero. The class-aware hierarchy admitted beet parents only. The class-agnostic hierarchy admitted any plant, while using the same beet-trained leaf predictions.

## E. v1.1 tiny weed review

The [v1.1 study](materials-and-methods.md#v11-tiny-weed-study) compared five systems on the same field pipeline. The selected detector, **Model B**, replaced the original `tiny.onnx` graph. The ten other graphs retained their original weights. The browser still passes 608-pixel windows to the tiny detector at a side length of 672 pixels and applies potato review before tiny weed review.

### Detection and verification heads

The compact detector A and larger detector B use output strides 8, 16 and 32. For a 672 × 672 input, their three feature maps provide 84² + 42² + 21² = 9,261 locations. Each location supplies four box parameters, two class scores and 32 mask coefficients. A separate tensor contains 32 mask prototypes at 168 × 168 pixels. Both models retain the class order crop, weed.

For C, we upsampled the stride-8 feature map by a factor of two with nearest-neighbor interpolation, concatenated it with the stride-4 backbone features and projected the result with a 1 × 1 convolution. The segmentation head received the original three scales followed by the additional P2 scale. This preserved the prototype resolution and increased the total to 37,485 locations. D used the same architecture after additional hard-negative training.

System E paired D with a separate patch verifier. For each proposal left after duplicate suppression, the verifier received a 48 × 48 RGB square spanning twice the longer box side. It transformed each channel value *x* in [0, 1] to 4(*x* − 0.4). Seven 3 × 3 convolution blocks with batch normalization and ReLU had 16, 24, 32, 32, 48, 64 and 80 output channels and strides 2, 1, 2, 1, 2, 1 and 2. A flattened 80 × 3 × 3 feature map fed a dropout layer (0.20) and a three-way classifier for background, crop and weed. The network had 110,323 trainable parameters.

The [score adjustment](../app/v11/detail.js) for E multiplied the detector's weed odds by [*p*/(1 − *p*)]<sup>λ</sup>, where *p* was the verifier weed score clipped to [0.05, 0.95]. Candidates were then sorted by adjusted score. This could change the order and acceptance of proposals. A weed absent from D’s proposals could not be recovered by verification. The deployed B model skips this step.

### Validation settings

Each detector used the eight admission thresholds 0.20, 0.26, 0.32, 0.38, 0.44, 0.50, 0.56 and 0.62, crossed with five matched-pair thresholds (off, 0.15, 0.25, 0.35 and 0.45), three minimum areas (144, 225 and 289 px²) and two blending fractions (0.75 and 1). E additionally evaluated λ = 0.25, 0.55 and 1. The table shows the retained settings under the [validation selection rule](materials-and-methods.md#v11-tiny-weed-study). The score in the last column uses β = 1.25. Selection first compared eligibility tiers, then scores within a tier.

| System | New box | Matched pair | Min. area (px²) | λ | Tier | Validation F<sub>1.25</sub> |
|---|---:|---:|---:|---:|---:|---:|
| v1.0 retuned control | 0.32 | 0.15 | 225 | — | 2 | 0.4425 |
| A | 0.38 | 0.25 | 225 | — | 1 | 0.4396 |
| **B** | **0.32** | **0.25** | **225** | **—** | **3** | **0.4514** |
| C | 0.26 | 0.25 | 225 | — | 3 | 0.4486 |
| D | 0.20 | Off | 289 | — | 2 | 0.4416 |
| E | 0.32 | 0.15 | 289 | 0.25 | 1 | 0.4478 |

All retained settings used a blending fraction of 1, an unmatched prior score floor of 0.72 and a maximum new box length of 30 px. The control changed the original detector’s operating point and was excluded from the competition among A–E.

### Model B in the application

The [three settings](../app/v11/settings.json) reuse the same proposals. The thresholds below apply at the default Weeds slider of 32%.

| Menu choice | CSV value | New box threshold | Matched pair threshold | Min. new area (px²) |
|---|---|---:|---:|---:|
| Standard | `standard` | 0.32 | 0.25 | 225 |
| Fewer alerts | `strict` | 0.44 | 0.25 | 144 |
| Wider search | `wide` | 0.26 | 0.15 | 225 |

For each existing weed shorter than 42 pixels, the reviewer selected the best unused specialist proposal with IoU > 0.19. If **both** boxes were shorter than 30 pixels and the existing score was below 0.72, the specialist score had to reach the matched-pair threshold. A failed match consumed the specialist proposal and removed the existing weed. Accepted pairs used the coordinate blending rule in section D. The new-box area rule applied only to additions. Fewer alerts therefore raises the score requirement while allowing some smaller additions. Its output need not be a subset of Standard.

For either threshold *t*, a specialist score *s* was converted to odds *s*/(1 − *s*) × (0.32/0.68) × (1 − *t*)/*t*. The corresponding probability-scale score was compared with the current Weeds slider. The transformation aligns settings with the slider. It does not calibrate the probability that a weed is present.

The [local builder](../app/README.md#build-v11-with-the-model-b-detector) checks the selected Model B file and assembles the v1.1 page. The field CSV records the model and review setting alongside the ordinary confidence filters. The [results](results-and-discussion.md) compare full-photo detections after final mask competition.

[Return to Materials and Methods](materials-and-methods.md) · [Field evaluation](materials-and-methods.md#paired-field-evaluation) · [Training commands](training.md)
