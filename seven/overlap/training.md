# Training and evaluating Leaf boundaries

[Field comparison](README.md) · [Data and licenses](../SOURCES.md) · [Preparation](prepare.py) · [Training code](fit.py) · [Validation and test code](study.cjs)

## Study design

We asked whether manual leaf outlines from a controlled environment could help distinguish visible leaves in crowded outdoor maize images. We used the same field split, automatic plant masks and leaf evaluation rules as [Crowded leaves](../crowd/README.md#materials-and-methods). All models started from the same Mixed checkpoint. A control received an equal number of optimizer steps on field data alone. Additional runs introduced individual Arabidopsis masks, emphasized pixels at leaf boundaries and simulated crossings.

### Source images and masks

Scorza, Bernotas and McCormick (2019) released the [PS-Plant training dataset](https://doi.org/10.7488/ds/2514) through the University of Edinburgh under [CC BY 4.0](https://datashare.ed.ac.uk/server/api/core/bitstreams/ae875f5f-2fd6-47ea-a9f7-866ed8687388/content). Their [description](https://datashare.ed.ac.uk/server/api/core/bitstreams/76ce045d-aefb-4d15-a4b2-dda8491091bb/content) documents 21 *Arabidopsis thaliana* plants imaged repeatedly. The authors traced individual leaves manually. We used only the processed grayscale PNGs and their matching color-coded labels. We reserved every June capture for evaluation and used November for training. This calendar split keeps consecutive observations in each series together. Both partitions come from the authors’ training archive.

| Acquisition | Use | Frames | Original visible IDs | IDs after resampling |
|---|---|---:|---:|---:|
| November 2017 | Training | 143 | 1,583 | 1,578 |
| June 2017 | Separate evaluation | 78 | 739 | 738 |

Counts refer to leaf appearances across frames. The same leaf can appear on multiple dates. We counted a nonblack mask color once per image, retaining disconnected regions with the same color. Completely hidden leaves have no visible pixels. The [source inventory](source.json) reports per-frame counts. For each partition it records the SHA-256 digest of the concatenated binary digests of the grayscale and label PNGs in sorted frame order.

[Preparation](prepare.py) read the source ZIP directory and two contiguous image folders using byte ranges. It verifies both range hashes and the ZIP checksums, and also supports a complete local ZIP. Every PNG has 650 columns and 560 rows. We centered a square crop on the bounding box of the union of visible leaf masks. Its longer plant dimension spanned 104 pixels in a 128 × 128 crop. We sampled intensity bilinearly and instance IDs by nearest neighbor. Six very small IDs disappeared at this stage. We report this loss before training or scoring.

To approximate the brightness and color range of the field training crops, we transformed grayscale intensity within each plant. We subtracted the foreground median and divided by half the difference between the 95th and 5th percentiles, with a minimum divisor of 10. We clipped the result to [−2, 2], multiplied by (34, 48, 41), added (75, 113, 85) and rounded into the eight-bit range. These are simulated colors. The transform cannot supply missing spectral information.

### Field supervision

The field bank contained 221 WeedsGalore training plants with 878 AI-assisted blade annotations. Each plant had two [crop slots](../crowd/training.md#leaf-annotations-and-paired-crops). The first used the reference outline, the second an automatic proposal where available. We retained the original [Mixed augmentation](../crowd/leaves.py), including rotation, reflection, random scale and shift, simulated missing tissue, and color perturbations. The probability of sampling the second slot was 0.52. PS-Plant crops had the same foreground in both slots. Pixels beyond the support received RGB intensity 16 in all channels. The model input was a normalized 96 × 96 image.

### Four fits

We shuffled the 221 field crops once per epoch, repeated the first four shuffled indices and formed 15 batches of 15 field crops. Five additional samples drawn with replacement completed each batch. Each of the 80 epochs contained 300 training views. The control drew the additional samples from the field bank. The remaining runs drew them from November, giving each run 6,000 PS-Plant views over training.

| Run | Additional data or objective | Training loss, first → last epoch |
|---|---|---:|
| [Control](control/leaf.f16) | Field crops only, original objective | [0.2759221 → 0.2603903](control/loss.csv) |
| [Transfer](transfer/leaf.f16) | PS-Plant crops, original objective | [0.2851698 → 0.2389237](transfer/loss.csv) |
| [Boundary](boundary/leaf.f16) | Transfer with more weight on boundaries and displacement at seams | [0.4055478 → 0.3420527](boundary/loss.csv) |
| [Layered](layered/leaf.f16) | Boundary plus simulated occlusion of field blades | [0.4365389 → 0.3626153](layered/loss.csv) |

For Layered we paired each augmented PS-Plant crop with three field views. A randomly selected foreground pixel identified a donor blade, favoring larger visible leaves. We copied its pixels and assigned it a separate ID when its intersection with marked field tissue was at least 12 pixels and an independent uniform draw was below 0.55. The overwritten tissue disappeared from the underlying reference blade. This synthetic example teaches visible boundaries. It does not specify botanical attachment or recover hidden surfaces.

We [recomputed targets](fit.py) after all transformations, with up to 20 positive IDs. Blades with fewer than 12 pixels were excluded from positive targets. The original objective combined foreground binary cross-entropy (0.12), center heatmap loss (1.80), displacement loss (1.20) and seam binary cross-entropy (0.16). Unmarked portions of the target plant had no foreground loss. A seam was a retained blade pixel with another positive ID in its 3 × 3 neighborhood. We used inverse square root area weighting for displacement. Boundary and Layered multiplied the relative weight of seam pixels in that term by four and increased the seam coefficient to 0.38. The different loss scales preclude ranking models by training loss.

All fits fine-tuned the full [U-Net](../train.py) with fused AdamW, weight decay 0.005, one-cycle peak learning rate 0.00065, a 10% rising phase, fixed momentum parameters, gradient norm clipping at 3 and CUDA mixed precision with initial scale 512. We set the NumPy and PyTorch seeds to 9721. Each fit used 1,200 scheduled updates and exported the final weights in binary16. The [model digests](SHA256SUMS.json) identify the tested files. GPU training may vary across machines.

## Selection before testing

A preliminary [plant mask study](parents.cjs) compared 20 repair rules on all 26 validation tiles. A crossing was covered when its matched parent included at least 60% of the marked blade. Among eligible alternatives the best secondary score came from changing the repair cutoff from 0.72 to 0.66. Coverage remained 22/53 and tiny weed matches fell from 789 to 782 of 1,494. We retained the original 0.72 cutoff and all other plant settings for every leaf comparison. The [plant report](parents.json) records the preliminary ranking and its constraints.

We first compared Mixed, Control, Transfer and Boundary under 12 decoding settings each. We combined three secondary peak thresholds (0.20, 0.32, 0.44), two displacement settings (0.82 without center refinement, 0.94 with refinement) and optional [local smoothing](infer.js) of center votes. Smoothing averages predictions from four neighboring pixels and downweights disagreement, uncertain foreground and seams. No setting increased the 12/53 validation matches at crossings.

We then added Layered under the same 12 settings and compared two alternate crop sizes for all five networks. For plants with area ≥400 analysis pixels, the longer plant dimension spanned 60 or 88 pixels in the same 96-pixel input. The original size was 76 pixels. These variants used center refinement, no smoothing and a secondary peak threshold of 0.20 or 0.32. The 80 configurations used two orientations, a suppression radius of eight crop pixels and a foreground cutoff of 0.40.

We ranked settings by a weighted sum of crossing match rate (0.50), all-blade match rate (0.20), small weed blade match rate (0.10), complete-plant leaf PQ (0.15) and complete-plant leaf F1 (0.05). We allowed declines relative to Mixed of at most one percentage point for all blades and two points each for small weed blades, complete-plant PQ and complete-plant F1. The selected external candidate also had to exceed the baseline crossing count and weighted score to pass. The [validation report](validation.json) includes the complete grid. Validation informed both the follow-up design and the choice of settings, making its estimates optimistic.

We froze the [selection and comparisons](selection.json) before scoring either holdout. As a check on scale, we ran Mixed and Control with exactly the selected decoder. During validation we skipped leaf prediction on plants outside the matched set after imposing the 320-plant limit. Field testing and browser inference process all retained plants. We reused unchanged features for smaller plants across scales. We compared the baseline evaluation rows against the entire prior release before writing the test report.

## Reproduction

Run from the repository root with the [existing environment](../README.md#reproduce-the-study), Python 3.12, NumPy, OpenCV, PyTorch and Node.js 24. A CUDA GPU is needed to refit. The PS-Plant preparation step fetches approximately 33 MB from the open University archive. Alternatively append the path to the original ZIP to that command. Keep working directories separate from the released files.

### Fit the four models

Follow the [Crowded leaves training instructions](../crowd/training.md#reproduce-the-fits) first to create `run/field`, `run/crowd/crops.npy` and `run/crowd/mixed/model.pt`. Each fit below writes a new checkpoint, log and browser weights in its own folder.

```sh
python seven/overlap/prepare.py run/overlap
python seven/overlap/fit.py run/crowd/crops.npy run/overlap run/crowd/mixed/model.pt control
python seven/overlap/fit.py run/crowd/crops.npy run/overlap run/crowd/mixed/model.pt transfer
python seven/overlap/fit.py run/crowd/crops.npy run/overlap run/crowd/mixed/model.pt boundary
python seven/overlap/fit.py run/crowd/crops.npy run/overlap run/crowd/mixed/model.pt layered
```

### Evaluate released weights

For a clean run, place the [WeedsGalore ZIP](../SOURCES.md#weedsgalore) in `run`. The next block creates the field arrays and copies released weights. Skip the first two commands if both datasets were prepared above. Omit the third command when evaluating your own four newly fitted networks.

```sh
python seven/prepare.py run/weedsgalore-dataset.zip run/field
python seven/overlap/prepare.py run/overlap
python -c "import shutil; [shutil.copytree('seven/overlap/'+k,'run/overlap/'+k) for k in ('control','transfer','boundary','layered')]"
python seven/crowd/prepare.py val run/field run/crowd
python seven/crowd/prepare.py test run/field run/crowd
python -c "import shutil; shutil.copytree('seven/stem/B','run/crowd/B',dirs_exist_ok=True); shutil.copytree('seven/crowd/repair','run/crowd/repair',dirs_exist_ok=True); shutil.copy('seven/crowd/selection.json','run/crowd/selection.json')"
node seven/stem/maps.cjs val run/field run/crowd plants B
node seven/crowd/cache.cjs val run/field run/crowd 1
node seven/overlap/parents.cjs val run/field run/crowd
node seven/overlap/study.cjs val run/field run/crowd run/overlap
node seven/stem/maps.cjs test run/field run/crowd plants B
node seven/crowd/cache.cjs test run/field run/crowd 1
node seven/overlap/study.cjs test run/field run/crowd run/overlap
python seven/overlap/paired.py run/overlap/results.json run/overlap/intervals.json
node seven/overlap/rosettes.cjs run/overlap
node seven/overlap/check.cjs
```

The evaluation writes new reports to `run/overlap` and the parent comparison to `run/crowd`. The final [offline verification](check.cjs) checks the released files independently. Use the released parent and repair weights for the baseline comparison. The original leaf model always comes from `seven/crowd/mixed/leaf.f16`.
