# Training the leaf attachment models

[Data sources and credits](../SOURCES.md) · [Earlier plant and leaf models](../association/methods.md) · [Target preparation](prepare.py) · [Training script](fit.py)

We trained two networks to estimate **where a visible leaf begins** and **where the leaves of a plant appear to meet** in an overhead RGB image. An occluding leaf may hide the segment between these locations. Both targets describe the two-dimensional projection. Establishing an anatomical insertion point or a three-dimensional stem position would require additional observations.

## Images and annotations

We retained the [WeedsGalore spatial split](../SOURCES.md#weedsgalore) of 104 training, 26 validation and 26 test tiles. Celikkan et al. supplied the imagery, plant identities and classes. We used the project’s [RGB conversion and plant labels](../prepare.py), with maize coded as 1 and four weed classes pooled as 2. The table counts only tiles and plants with supplemental annotations.

| Annotation file | Tiles | Maize plants | Weed plants | Clear hubs | Inferred hubs | Maize blades | Weed blades |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Training](train.json) | 50 | 117 | 73 | 138 | 52 | 346 | 280 |
| [Validation](val.json) | 21 | 18 | 9 | 21 | 6 | 62 | 38 |
| [Test](test.json) | 15 | 22 | 12 | 16 | 18 | 93 | 49 |

AI assistants examined RGB images and reference plant masks. Each record identifies a plant by tile and instance ID. Coordinates use zero-based `[x,y]` pixels from the upper left of the 600 × 600 tile. The **hub** marks the projected maize whorl or weed rosette, located by visual convergence of the blades independently of the mask centroid. A *clear* hub was discernible. An *inferred* hub had lower visibility because of overlap, occlusion or limited resolution. Each marked blade has a polygon, a **base** at its visible end toward the hub and a separate **point** inside the blade. A base can coincide with the hub.

The annotation procedure varied across dates and splits.

- **May training.** On 47 plants, the assistant marked hubs, bases and blade interiors visually and adjusted locations to the corresponding masks. Directions from the hub to the marked blades partitioned the parent mask by angular proximity. Outlines followed the connected region containing each interior point.
- **June training.** On 143 plants, the assistant identified hubs visually. Blade sketches combined a subset of the earlier [maize](../blades.json) and [weed](../broad.json) outlines with new centerlines of specified width or ellipses. Bases followed visible line starts where available. Otherwise, a near edge facing the marked hub supplied the base, with a small preference for interior pixels. Interior points favored locations away from edges. Twenty-three plants provided hub and plant supervision only.
- **Validation.** The assistant visually traced visible blade regions, clipped them to their parent masks, trimmed single-pixel spurs and checked that rasterized blades did not overlap. Landmarks were adjusted locally when needed.
- **Test.** The assistant placed radial separators by eye, added cuts where needed and outlined the connected region around each marked blade in the reference mask. Thin tips and small irregularities can disappear during contour extraction.

Validation and test annotators placed marks without viewing model predictions. The samples favor recognizable junctions and separable blades. Hidden tissue, emerging leaves and unresolved regions may be absent. These partial annotations lack independent expert verification. Differences in tracing technique and visibility can affect comparisons across splits. The records cannot establish complete leaf counts.

## Preparing the targets

[Preparation](prepare.py) checks unique plant keys, class and instance membership, coordinate bounds and containment of each distinct point and base in its polygon. OpenCV fills the polygons in list order and clips them to the parent ID. At shared pixels, the first blade takes precedence. Training restores each marked point and base to its own blade. Validation and test require these assignments to hold without correction and store masks as row-major pixel indices.

Each training plant supplies one 288 × 288 window centered on the annotated hub. RGB extends by reflection at tile edges. The 14-channel half-precision array stores RGB, parent and marked-blade masks, two displacement pairs, a hub heatmap, a heat validity mask, a reliability factor, an inverse size factor and a separate classification validity mask. **Only RGB enters the network.** The remaining channels supply supervision.

For a parent of area *A* pixels, the hub target is a unit-peak Gaussian with standard deviation `clip(0.115 × √A, 1.8, 7)` pixels. The Gaussian and both validity masks are zero outside the original tile. Within the tile, classification uses the selected parent and background pixels (instance ID 0). The heat mask also includes locations where the Gaussian exceeds 0.1. This lets a junction near a neighboring plant supply a heat target without treating the neighbor as background. Every parent pixel has a vector to its hub. Each marked blade pixel also has a vector to that blade’s base.

## Model and fitting procedure

We fine-tuned all layers of the [six-level U-Net](../train.py) separately from the project’s [B plant and D leaf checkpoints](../association/methods.md#training). B descends from the WeedsGalore plant model. D descends from the SoyCotton network adapted to field leaves. Both fits used the same 190 windows and 626 marked blades. Validation and test annotations supplied no gradient updates.

The seven output channels represent plant and blade logits, horizontal and vertical offsets to the base, horizontal and vertical offsets to the hub, and a hub heatmap logit. We initialized the plant output by negating the background filter and the blade output from the boundary filter. Both vector pairs inherited the centroid offsets, scaled by 0.75 for the base pair. The center filter initialized the heatmap.

**Augmentation.** Each epoch shuffled the plants once. Each window yielded a 192 × 192 crop with uniformly sampled rotation over a full turn, reflection with probability 0.5, inverse sampling scale 0.76–1.24 and independent shifts of up to 32 source pixels per axis. RGB used bilinear interpolation and targets used nearest-neighbor sampling. We recovered each sampled source pixel from its hub displacement, corrected both vector pairs for the subpixel sampling offset and transformed them for scale, reflection and rotation. For RGB in [0, 1], augmentation varied gamma by ±0.28 around 1, overall gain by ±19%, channel gains by ±4.5% and brightness by ±0.026. With probability 0.30 per batch, we added Gaussian noise of standard deviation 0.012. We clipped intensities to [0, 1] and applied `4 × (RGB − 0.4)`.

**Loss.** The objective was `hub + base + 1.30 × heat + 0.09 × plant + 0.06 × blade`. For each term, the script normalized weighted pixel sums within each window, multiplied by 1.0 for clear hubs or 0.6 for inferred hubs, then averaged across the batch.

- **Hub and base** used smooth L1 loss with β = 0.1, summed over both vector components on parent and marked-blade pixels, respectively. Predicted offsets were multiplied by 64 to obtain pixels. Residuals were divided by `clip(√A, 12, 95)`.
- **Heat** added two means of the squared error between the sigmoid output and the Gaussian target. The first used the heat validity mask. The second weighted all real pixels by the Gaussian target itself.
- **Plant and blade** used binary cross-entropy with logits. Each term added a positive-pixel average to its regional average. The plant term used the classification mask. The blade term used only background and marked blade pixels, so unmarked parent tissue contributed no negative examples.

**Optimization.** Each fit ran for 104 epochs with batches of up to 16 plants, giving 12 updates per epoch and 1,248 scheduled updates. We used fused AdamW with weight decay 0.005, a one-cycle learning rate peaking at 0.0017 after a 10% rising phase, fixed momentum settings, gradient norm clipping at 3 and CUDA mixed precision with initial loss scale 512. NumPy and PyTorch seeds were 7153 for B and 7154 for D. Since seeds differed, the two runs also differed in sample order and augmentation.

The training logs for [B](B/loss.csv) and [D](D/loss.csv) contain epoch means over batches. The component columns include their objective coefficients. Each fit saves the final state and [exports](../export.py) the weights with batch normalization folded into the convolutions and parameters stored in binary16.

## Reproduce the fits

Run from the repository root with a fresh `run/` directory. Follow the [environment and archive instructions](../README.md#reproduce-the-study). The WeedsGalore archive suffices to prepare stem targets. Refitting D also requires SoyCotton. Training requires a CUDA GPU and loads the training array into GPU memory.

```sh
python seven/prepare.py run/weedsgalore-dataset.zip run/field
python seven/stem/prepare.py train run/field run/stem
python seven/stem/prepare.py val run/field run/stem
python seven/stem/prepare.py test run/field run/stem
```

The outputs in `run/stem/` are `stem.npy`, `val-masks.json` and `test-masks.json`. To obtain the starting checkpoints, prepare SoyCotton and complete the [original training commands](../README.md#reproduce-the-study) through the blade fit. The first two commands below refit B and D following the [association protocol](../association/methods.md#reproduction). The stem fits require the PyTorch state dictionaries.

```sh
python seven/association/fit.py run/field run/parents/B B
python seven/association/leaves.py run/field run/blade run/parents/D
python seven/stem/fit.py run/stem run/parents/B/model.pt B
python seven/stem/fit.py run/stem run/parents/D/model.pt D
```

Each run writes `model.pt`, `stem.f16` and `loss.csv` under `run/stem/B` or `run/stem/D`. Repeating a fit in the same directory replaces those files. GPU results may vary across environments.
