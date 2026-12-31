# Training leaf models on individual plants

[Data sources and credits](../SOURCES.md) · [Earlier leaf model D](../association/methods.md#training) · [Crop preparation](prepare.py) · [Training code](fit.py)

We tested two ways to teach a leaf model to distinguish neighboring blades when a plant occupies few pixels. **Focus** brought plants to a common image scale. **Cross** used the same crops and added artificial occlusion and loss of image detail. Both fits started independently from the project’s leaf checkpoint D.

## Training material

We used RGB images and plant masks from the WeedsGalore training split (Celikkan et al., 2025). The [earlier annotations](../stem/training.md#images-and-annotations) included 190 plants. We excluded 23 with only a junction mark. The [supplement](train.json) added previously unmarked weeds. Tile counts overlap across the two sources. Each tile and plant ID combination appears once.

| Source | Distinct tiles | Maize plants | Weed plants | Maize blades | Weed blades |
|---|---:|---:|---:|---:|---:|
| [Earlier outlines](../stem/train.json) | 49 | 95 | 72 | 346 | 280 |
| [Small weeds](train.json) | 16 | 0 | 28 | 0 | 124 |
| Combined | 55 | 95 | 100 | 346 | 404 |

For the supplement, an AI assistant screened plants with mask areas of 179–509 pixels and visually distinguishable blades. On enlarged RGB crops with reference plant masks, the assistant marked an apparent rosette junction, blade interiors and separating directions without consulting predictions. Each outline followed the connected region containing its interior mark within the corresponding sector. The 124 added outlines covered **15–130 pixels each** at native resolution (median 58). Selection favored separable blades. These approximate labels lack expert verification and may omit occluded or unresolved tissue.

## Crop preparation and augmentation

[Preparation](prepare.py) reused the [polygon rasterizer](../stem/prepare.py), clipping blades to their plant and resolving shared pixels in annotation order before restoring marked interior and base pixels. Each plant contributed one 128 × 128 crop centered on its bounding box. The longer box dimension mapped to 104 pixels, preserving aspect ratio. RGB used bilinear interpolation. Plant masks and leaf IDs used nearest neighbors. The resulting array held 195 crops with five channels. Junction and base coordinates supplied no regression targets in these fits.

Each epoch sampled a 96 × 96 view per plant with random rotation over a full turn, reflection with probability 0.5, independent shifts up to three source pixels per axis and a nominal plant span of 66–85 pixels before rotation. Cross added two perturbations before color adjustment.

- With probability 0.52 per crop, a foreground pixel selected a donor blade from the preceding crop in the shuffled batch, wrapping at the batch boundary. Larger visible blades were more likely to be selected. The donor replaced underlying RGB and leaf IDs and expanded the plant mask wherever it extended beyond the recipient.
- With probability 0.42 per crop, area averaging reduced RGB to a square with side length 16, 24, 32 or 48 pixels, chosen once per batch. Bilinear interpolation restored the 96 × 96 image.

Both runs varied gamma (0.76–1.24), gain (0.83–1.17), channel gains (0.95–1.05) and brightness (±0.025), then added Gaussian noise with standard deviation 0.009. Pixels outside the plant took the value 16/255 in all channels. The network received only RGB, clipped to [0, 1] and transformed as `4 × (RGB − 0.4)`.

## Targets and fitting

We fine-tuned all layers of the [six-level U-Net](../train.py). We doubled the initial weights and biases of D’s two displacement outputs to express offsets in units of 32 pixels. Targets were recomputed after augmentation for visible blades of at least 12 pixels in the sampled view.

| Term | Coefficient | Target and loss |
|---|---:|---|
| Foreground | 0.12 | Binary cross-entropy on marked blades and exterior pixels, with exterior weight 0.10. Unmarked plant tissue carried no foreground penalty. |
| Centers | 1.80 | Maximum of Gaussians at visible blade centroids, with width `clip(0.17 × √area, 2.2, 5.2)` pixels. Squared error combined a mean weighted threefold inside the plant with a second mean weighted by the target heatmap. |
| Displacement | 1.20 | Smooth L1 (β = 0.1) on both offsets toward each blade’s centroid, weighted by `1 / √max(area, 16)` within marked blades. |
| Seams | 0.16 | Binary cross-entropy on marked pixels. A 3 × 3 neighborhood containing different retained blade IDs defined a seam and received sevenfold weight. |

The [fitting script](fit.py) normalized each weighted error per crop and averaged over the batch. Both runs used seed 9162 for NumPy and PyTorch, fused AdamW with weight decay 0.005, a one-cycle schedule peaking at 0.0019 after a 10% rising phase, gradient norm clipping at 3 and CUDA mixed precision with initial loss scale 512. The 195 shuffled crops yielded ten batches of up to 20 plants per epoch and 1,440 scheduled updates over 144 epochs. We [exported](../export.py) the final weights in binary16.

| Run | Epoch 1 loss | Epoch 144 loss | Released files |
|---|---:|---:|---|
| Focus | 0.6404623 | 0.2221172 | [Log](focus/loss.csv) · [Weights](focus/leaf.f16) |
| Cross | 0.6534662 | 0.2810149 | [Log](cross/loss.csv) · [Weights](cross/leaf.f16) |

Logs report epoch means over batches. Component columns include their coefficients. The two augmentation distributions differ, so training losses alone cannot establish which model generalizes better.

## Reproduce the fits

From the repository root, follow the [environment, archive and training instructions](../README.md#reproduce-the-study) through the original blade fit to obtain `run/field` and `run/blade`. The first command below [fits D](../association/leaves.py) using the [association protocol](../association/methods.md#reproduction). Skip it if `run/parents/D/model.pt` is already available. Fine-tuning requires this PyTorch checkpoint and a CUDA GPU.

```sh
python seven/association/leaves.py run/field run/blade run/parents/D
python seven/detail/prepare.py train run/field run/detail
python seven/detail/fit.py run/detail run/parents/D/model.pt focus
python seven/detail/fit.py run/detail run/parents/D/model.pt cross
```

Preparation writes `run/detail/crops.npy`. Each fit writes `model.pt`, `leaf.f16` and `loss.csv` in its own subdirectory of `run/detail`. Repeating a fit replaces those files. GPU results can vary across environments.

## Assisted analysis of one plant in a rough box

The [box model](boxfit.py) estimates the visible mask and class of a single plant specified by a rectangle. This gives the leaf model a second way to locate its parent plant. A user must first recognize the plant of interest. The experiment therefore measures segmentation given a location and cannot establish automatic detection or field counting accuracy.

### Training the plant mask

We initialized the U-Net from [plant checkpoint B](../association/methods.md#training). Each WeedsGalore training instance with at least 64 visible pixels and an ID from 1 to 254 supplied one example, yielding **5,061 plants**. We extracted a 128 × 128 context window centered on the visible bounding box, mapping its longer side to 72 pixels. RGB used bilinear interpolation, IDs used nearest neighbors and edges used replicated border pixels.

During training we independently shifted each side uniformly by up to 12% of the corresponding box dimension. We recentered a 96 × 96 view on the perturbed box, again mapping its longer side to 72 pixels. Augmentation varied gamma (0.74–1.26), gain (0.82–1.18), channel gains (0.955–1.045) and brightness (±0.026), with Gaussian noise of standard deviation 0.009. After clipping RGB to [0, 1], we encoded box membership in blue as `(127 × blue + 128 × inside) / 255`. Red and green retained their augmented values. Each batch independently underwent transposition and horizontal and vertical flipping with probability 0.5 per operation.

The objective combined three-class cross-entropy, foreground Dice loss and two auxiliary binary cross-entropies. The class target retained maize or weed only on the specified plant. Cross-entropy weights were 4 on that plant, 3 on neighboring plants and 1 on background. The neighbor and boundary terms had coefficients of 0.16 and 0.13, with positive pixels weighted fourfold and sixfold, respectively. A 3 × 3 morphological gradient defined the boundary. ID 255 was excluded from supervision.

We used seed 9305, fused AdamW with weight decay 0.005, a one-cycle schedule peaking at 0.0017 after a 10% rising phase, gradient norm clipping at 3 and CUDA mixed precision with initial loss scale 512. Each of 24 epochs comprised 159 batches of up to 32 plants, for 3,816 scheduled updates. The [training loss](box/loss.csv) averaged 1.1552159 in epoch 1 and 0.5786645 in epoch 24. We exported the [final weights](box/box.f16).

### Simulating a box and scoring the mask

[The evaluation](box.cjs) generated one prompt per annotated plant from the bounding rectangle of its visible reference mask. Each side moved independently by up to 10% of the original width or height before rounding to pixels and clipping to the image. The random sequence was seeded from 8127 and the tile and plant identifiers. All settings used the same prompts. The model received RGB and the perturbed rectangle. The exact reference mask remained available for scoring. These simulated prompts do not measure variation among human users.

The [`isolate` function](infer.js) uses the same 96 × 96 framing and blue-channel encoding. It averages aligned logits over the chosen orientations, then thresholds the combined maize and weed probability within the rectangle extended by 14% of its dimensions on each side, rounded up. It retains a single mask if at least ten pixels qualify. The summed maize minus weed logit over those pixels determines the class, with ties assigned to maize.

We compared one, two or four [orientations](../association/infer.js) at probability cutoffs of 0.35, 0.50 and 0.65 on 54 validation plants in 21 images. We maximized mean plant intersection over union (IoU), assigning zero to missed or misclassified plants and preferring fewer passes in ties. **Four orientations and a cutoff of 0.65** gave a [validation mean of 0.7205](box-validation.json). We fixed [these settings](box-selection.json) for testing.

For the main test panel of 69 plants in 16 images, the selected Focus network analyzed each predicted mask. A leaf could match only if the parent had the correct class and plant IoU ≥ 0.50. The [same one-to-one leaf matching rule](bench.cjs) required leaf IoU ≥ 0.50. All 288 marked blades remained in the denominator, including those on missed parents. The separate `hold` run reuses the fixed settings and scores both automatic methods on the additional panel.

### Refit the box model

Prepare `run/field` as above and [refit B](../association/methods.md#reproduction) to obtain `run/parents/B/model.pt`. From the repository root, run the following command.

```sh
python seven/detail/boxfit.py run/field run/parents/B/model.pt run/detail/box
```

The fit writes `model.pt`, `box.f16` and `loss.csv` to `run/detail/box`.
