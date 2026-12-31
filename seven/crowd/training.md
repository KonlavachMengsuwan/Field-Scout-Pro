# Training for crowded foliage

[Data sources and credits](../SOURCES.md) · [Plant proposals](proposals.cjs) · [Mask preparation](prepare.py) · [Plant fitting](refit.py) · [Leaf fitting](leaves.py)

In crowded foliage, a plant mask may miss a blade tip or include part of a neighbor. We trained **Repair** to revise an automatic plant mask using nearby RGB context. We then trained two leaf models independently from Focus. **Clean** started each crop from the reference plant outline. **Mixed** also sampled outlines predicted by the plant detector. Both leaf models experienced simulated loss of visible tissue.

## Plant proposals and repair targets

We retained the [WeedsGalore spatial split](../SOURCES.md#weedsgalore) and used only its 104 training tiles for fitting. The [proposal script](proposals.cjs) applied the released [plant model B](../association/B/parent.f16) once per 600 × 600 RGB tile and grouped instances with [`broadJoin`](../association/infer.js). The resulting `proposals.u16` stores one unsigned 16-bit instance ID per pixel in training order. B had already trained on these tiles, so its proposals may contain fewer errors than predictions on unfamiliar fields.

For each proposal of at least 70 pixels, [Repair](refit.py) chose the reference plant with the largest intersection, ignoring IDs 0 and 255. The intersection had to cover at least 32% of the proposal and 27% of the reference. Several proposals could share one target. This yielded **4,442 examples** (1,402 maize and 3,040 weed) from 4,335 distinct reference plants.

Each 160 × 160 window centered on the proposed bounding box, mapping its longer side to 80 pixels. We sampled RGB bilinearly with replicated borders and masks by nearest neighbor. The five stored masks encoded the initial proposal, the target plant class (1 maize, 2 pooled weeds, 0 elsewhere), neighboring vegetation, the target’s 3 × 3 morphological gradient and valid pixels. Validity excluded ID 255 and positions outside the tile.

We sampled 128 × 128 views with full-circle rotation, random reflection, inverse scale 0.86–1.14 and independent shifts of up to four source pixels per axis. In 62.5% of draws, on average, a bilinearly enlarged 6 × 6 Gaussian noise grid altered the initial mask. Values above 0.65 admitted neighboring vegetation and values below −0.85 removed tissue. An independent 27.5% of draws dilated the mask with a 5 × 5 maximum filter. These operations left the supervision masks intact.

Repair inherited the [box model’s color augmentation and loss](../detail/training.md#training-the-plant-mask). The blue input channel became `(127 × blue + 128 × proposal) / 255`, using the augmented blue intensity in [0, 1] and the binary mask. The [objective](../detail/boxfit.py) added weighted three-class cross-entropy, foreground Dice loss, neighbor binary cross-entropy × 0.16 and boundary binary cross-entropy × 0.13. Class weights were 4 on the target, 3 on other plants and 1 on background. Positive neighbor and boundary pixels received fourfold and sixfold weights in their respective terms.

## Leaf annotations and paired crops

The [earlier leaf training set](../detail/training.md#training-material) supplied 195 plants and 750 marked blades. The [supplement](train.json) added 26 previously unmarked plants on nine training tiles, with 71 blades on 15 maize plants and 57 blades on 11 weeds. Across **57 distinct tiles**, the combined set contained **221 plants and 878 blades** (417 maize and 461 weed).

An AI assistant selected visually dense foliage, favoring compact masks and nearby vegetation. On enlarged RGB images and reference plant masks, the assistant marked likely junctions, blade interiors and separating directions without consulting model predictions. Each polygon followed the connected region around its interior point in the corresponding angular sector. The assistant reviewed the resulting overlays. All new junctions were inferred. Curved blades may be truncated and adjacent tissue may merge. The sketches lack expert verification and cannot establish hidden boundaries or occlusion order. Original imagery and masks are credited to [Celikkan et al. under CC BY 4.0](../SOURCES.md#weedsgalore).

[Preparation](prepare.py) checked unique plant keys and reused the [blade rasterizer](../stem/prepare.py) and [128 × 128 crop geometry](../detail/prepare.py). Each reference plant received two crop slots. The first used the reference mask. The second used the automatic proposal with greatest intersection if it covered **more than 36%** of the reference and **more than 40%** of its own area lay on that reference. This succeeded for 205 plants. The remaining 16 reused their reference crop. Each slot stored RGB, the selected mask, blade IDs clipped to that mask and the intersection with the reference plant. This last mask let the loss treat tissue borrowed from a neighbor as exterior while ignoring untraced target tissue in the foreground term.

[Clean and Mixed](leaves.py) each sampled one 96 × 96 view per plant per epoch. Mixed chose the second slot with probability 0.52. Both runs used [Focus geometry and color augmentation](../detail/training.md#crop-preparation-and-augmentation). In 25% of draws, pixels at or below −0.97 on an enlarged 6 × 6 Gaussian noise grid were removed from the selected mask, blade IDs and intersection mask. Exterior RGB was set to 16/255. All three models used input normalization `4 × (RGB − 0.4)`.

We recomputed [Focus targets and losses](../detail/training.md#targets-and-fitting) on the augmented views, retaining blades of at least 12 pixels. Coefficients were 0.12 for foreground, 1.80 for centroid heatmaps, 1.20 for displacement and 0.16 for seams.

## Optimization and saved runs

All three fits updated the full [U-Net](../train.py) with fused AdamW, weight decay 0.005, a one-cycle learning rate with a 10% rising phase, fixed momentum settings, gradient norm clipping at 3 and CUDA mixed precision with initial loss scale 512. Seeds applied to both NumPy and PyTorch. We shuffled once per epoch and [exported](../export.py) the final weights in binary16.

| Model and weights | Starting checkpoint | Seed | Peak learning rate | Batch limit | Epochs × batches | Scheduled updates | Mean training loss, first → last epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| [Repair](repair/mask.f16) | Box | 9310 | 0.00125 | 24 | 18 × 186 | 3,348 | [0.6497472 → 0.5616475](repair/loss.csv) |
| [Clean](clean/leaf.f16) | Focus | 9377 | 0.00085 | 20 | 100 × 12 | 1,200 | [0.2370975 → 0.2393552](clean/loss.csv) |
| [Mixed](mixed/leaf.f16) | Focus | 9377 | 0.00085 | 20 | 100 × 12 | 1,200 | [0.3045709 → 0.2837799](mixed/loss.csv) |

Logs average the weighted loss terms across batches. The training inputs differ across runs, so these values alone cannot rank performance on new images.

## Reproduce the fits

From the repository root, follow the [environment and archive setup](../README.md#reproduce-the-study), then the [Focus](../detail/training.md#reproduce-the-fits) and [box](../detail/training.md#refit-the-box-model) fitting instructions. These produce `run/field`, `run/detail/focus/model.pt` and `run/detail/box/model.pt`. The proposal step reads the released B weights directly. The Python fits need a CUDA GPU and the PyTorch checkpoints.

```sh
node seven/crowd/proposals.cjs run/field run/crowd
python seven/crowd/prepare.py train run/field run/crowd
python seven/crowd/refit.py run/field run/crowd run/detail/box/model.pt
python seven/crowd/leaves.py run/crowd run/detail/focus/model.pt clean
python seven/crowd/leaves.py run/crowd run/detail/focus/model.pt mixed
```

The first two commands create `proposals.u16` and `crops.npy` in `run/crowd`. Each fit writes `model.pt`, `loss.csv` and its binary16 weights under `repair/`, `clean/` or `mixed/`. Repeating a fit replaces those files. GPU results can vary across environments.
