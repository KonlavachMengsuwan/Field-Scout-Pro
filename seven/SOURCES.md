# Data sources, model provenance and reuse

Konlavach Mengsuwan releases the twenty-two model weight files listed below, the accompanying sample photo adaptations, illustrated masks, AI-assisted leaf and junction annotations and derived study data under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Original photographs and labels retain the credits and CC BY 4.0 terms below. Licenses for software, earlier models, other illustrations and third-party components remain unchanged.

| Model file | Training inputs | Intended interpretation |
|---|---|---|
| `field.f16` | WeedsGalore training images, semantic classes and individual plant masks | Maize and pooled weed instances |
| `soy.f16` | SoyCotton v3 training images and individual leaf masks | Soybean and cotton leaf instances |
| `blade.f16` | The project’s SoyCotton leaf network, further trained with WeedsGalore training images, supplemental outlines, plant geometry, synthetic arrangements of leaf cutouts and additional SoyCotton training patches | Experimental leaf separation within field plants |
| [A](association/A/parent.f16) | WeedsGalore training plants, initialized from the original field training checkpoint | Stronger center prediction |
| [B](association/B/parent.f16) | WeedsGalore training plants, initialized from the same field checkpoint | Emphasis on adjacent plants |
| [C](association/C/parent.f16) | WeedsGalore training plants, initialized randomly | Adjacent plant training from scratch |
| [D](association/D/leaves.f16) | The project’s field leaf checkpoint, scaled training windows and WeedsGalore training masks | Leaf foreground and scale adaptation |
| [Attachment model B](stem/B/stem.f16) | Plant checkpoint B, fine-tuned on WeedsGalore RGB, plant masks and supplemental junction, blade and base annotations | Projected plant junctions and visible leaf bases |
| [Attachment model D](stem/D/stem.f16) | Leaf checkpoint D, which descends from the SoyCotton network, fine-tuned on the same WeedsGalore material as attachment model B | Projected plant junctions and visible leaf bases |
| [Focus](detail/focus/leaf.f16) | D leaf weights, WeedsGalore plant crops and AI-assisted blade masks | Individual visible blades |
| [Cross](detail/cross/leaf.f16) | Same training material plus synthetic occlusion and loss of image detail | Alternative leaf model for comparison |
| [Box-guided model](detail/box/box.f16) | B plant weights, WeedsGalore plants and perturbed reference rectangles | One plant within a user-supplied box |
| [Repair](crowd/repair/mask.f16) | Box-guided weights, automatic training proposals from B and WeedsGalore reference masks | Revise an automatic plant outline |
| [Clean](crowd/clean/leaf.f16) | Focus, reference plant crops and supplemental WeedsGalore blade sketches | Separate blades in a plant crop |
| [Mixed](crowd/mixed/leaf.f16) | Focus, reference and predicted plant crops and the same blade sketches | Separate blades after automatic plant refinement |
| [Control](overlap/control/leaf.f16) | Mixed and additional WeedsGalore training views | Matched training budget without PS-Plant |
| [Transfer](overlap/transfer/leaf.f16) | Mixed, WeedsGalore and PS-Plant November crops | Additional manual leaf supervision |
| [Boundary](overlap/boundary/leaf.f16) | Same inputs with extra loss on boundaries | Separate touching blades |
| [Layered](overlap/layered/leaf.f16) | Boundary training recipe with additional synthetic crossings | Leaf network for Leaf boundaries and the three parent comparisons |
| [Context](parents/context/parent.f16) | B with wider views of WeedsGalore training tiles | Plant context |
| [Contact](parents/contact/parent.f16) | B with additional supervision near WeedsGalore plant contacts | Second parent predictor in Plant ensemble |
| [Recovery](parents/recovery/mask.f16) | Repair with WeedsGalore proposals and synthetic missing or borrowed fragments | Wider local correction experiment |

For the [paired comparison](association/README.md), AI assistants added location annotations to WeedsGalore plant masks. The [validation panel](association/validation.json) contains 131 marked locations. Separate [May](association/early.json) and [June](association/late.json) test panels contain 277 new locations. The original plant classes and instance IDs come from Celikkan et al. The new points and within-plant pairings describe visually inferred leaves. They have no expert review. All new annotations and derived reports follow the CC BY 4.0 terms above. The [study protocol](association/methods.md) describes the modifications, selection and evaluation.

The [training procedure](README.md) started the two base networks from independent random initializations. All twenty-two weight files use parameters learned within this project. Sample images include resized RGB photographs and overlays showing estimated boundaries, IDs and parent links.

## WeedsGalore

Ekin Celikkan, Timo Kunzmann, Yertay Yeskaliyev, Sibylle Itzerott, Nadja Klein and Martin Herold (2025). [WeedsGalore: A Multispectral and Multitemporal UAV-Based Dataset for Crop and Weed Segmentation in Agricultural Maize Fields](https://doi.org/10.1109/WACV61041.2025.00467). *Winter Conference on Applications of Computer Vision*, 4767–4777. [GFZ data archive](https://doidata.gfz.de/weedsgalore_e_celikkan_2024/) · [Authors’ citation](https://github.com/GFZ/weedsgalore#citation) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The [original data ZIP](https://doidata.gfz.de/weedsgalore_e_celikkan_2024/weedsgalore-dataset.zip) contains `weedsgalore-dataset/LICENSE.txt`, which identifies the data license as Attribution 4.0 International. We checked the file directly. Its SHA-256 digest is `9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411`. The authors’ software has its own license. We wrote our own training and inference code.

The [field preparation script](prepare.py) preserves the supplied spatial split of 104 training, 26 validation and 26 test tiles at 600 × 600 pixels. We combined the RGB bands, rounded their 16-bit values to 8 bits and merged four weed categories. Plant masks supplied centers, displacement vectors and boundaries. On training tile `2023-06-15_0996`, ID 255 spans four weed categories. We excluded that ID from center and displacement targets while retaining its semantic labels.

**Additional leaf labels.** WeedsGalore provides whole-plant masks. On 11 training tiles an AI assistant traced [120 maize blades](blades.json) on 30 plants and [83 broadleaf weed leaves](broad.json) on 15 plants. For [leaf adaptation](adapt.py), we clipped these outlines to their parent masks. The resulting material comprised 135 plant-centered windows, 192 synthetic scenes with rotated and scaled cutouts, and 64 additional SoyCotton training patches. The outlines lack expert verification. Unmarked plant pixels may contain leaves.

Before viewing predictions, an AI assistant selected [47 leaf landmarks](landmarks.json) on 15 plants in five test tiles. These points were excluded from training. They favor conspicuous plants and support only a qualitative check of parent links.

**Plant-scale leaf records.** AI assistants traced additional visible leaf regions inside the plant masks of Celikkan et al. (2025). New [training](detail/train.json), [validation](detail/val.json), [test](detail/test.json) and [challenge](detail/challenge/test.json) records include partial polygons and visual interpretation of blade locations. Evaluation supplements also indicate apparent overlap and completeness. The [training methods](detail/training.md) describe the adaptations. The [earlier](detail/previous.jpg) and [new](detail/focus.jpg) browser views are cropped screen captures of the RGB maize row example with predicted leaf masks. These adaptations, derived results and the three weights follow the CC BY 4.0 terms above.

**Parent plant study.** The [field photograph](parents/photo.jpg) and [three comparison views](parents/README.md#inspect-a-plant) are magnified browser captures of the RGB conversion of validation tile `2023-06-15_0956` by Celikkan et al. (2025). Field Scout Pro added plant boundaries and color overlays. The [training code and protocol](parents/training.md) document modifications to training images, use of plant IDs and inherited supervision. The four images, three fitted models and derived evaluation records follow the CC BY 4.0 terms above.

**Crowded foliage.** AI assistants drew additional partial outlines and assigned crossing flags on the evaluation panels using RGB and plant masks from Celikkan et al. (2025). The [training](crowd/train.json), [validation](crowd/val.json) and [test](crowd/test.json) records describe the modifications. The [photo](crowd/photo.jpg), [earlier outlines](crowd/earlier.jpg) and [revised outlines](crowd/automatic.jpg) are cropped browser views of the RGB conversion of validation tile `2023-06-15_0956`. The annotations, views, study data and three weights follow the CC BY 4.0 terms above. See the [training protocol](crowd/training.md) for inherited inputs and updated objectives.

**Leaf attachment records.** AI assistants used the RGB images and plant masks of Celikkan et al. to mark projected whorls or rosettes, approximate blade outlines, visible proximal ends and interior points. The [training records](stem/train.json) cover 190 plants. Of these, 167 have 626 marked blades in total and 23 have only a junction marked. Separate [validation](stem/val.json) and [test](stem/test.json) records cover 27 plants with 100 blades and 34 plants with 142 blades, respectively. The [training methods](stem/training.md) document tracing, partitioning and clipping to the source plant masks. The marks are visual estimates without independent anatomical verification. These records, their derived data and both attachment weight files share the CC BY 4.0 terms above.

## SoyCotton v3

Thiago Henrique Segreto Silva (2025). [A Leaf-Level Dataset for Soybean–Cotton Detection and Segmentation](https://doi.org/10.6084/m9.figshare.28466636.v3). Figshare, version 3. [Version-specific license record](https://api.datacite.org/dois/10.6084/m9.figshare.28466636.v3) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Thiago H. Segreto, Juliano D. Negri, Paulo H. Polegato, João Manoel Herrera Pinheiro, Ricardo V. Godoy and Marcelo Becker (2026). [A Leaf-Level Dataset for Soybean-Cotton Detection and Segmentation](https://doi.org/10.1038/s41597-026-07092-8). *Scientific Data*, **13**, 872. The paper’s data availability statement confirms the dataset license. The license fields inside the annotation file are blank.

The verified archive contains 640 JPEG photographs from São Paulo, Brazil, with 7,221 soybean and 5,190 cotton leaf masks. The [preparation script](soy.py) decodes each COCO run-length record as one leaf, including records marked `iscrowd=1`. We rotated portrait frames clockwise, resized full images to 544 × 408 pixels and sampled the corresponding masks at output pixel centers. Smaller masks took precedence at overlaps. All 12,411 leaf IDs remained represented.

The archive supplies no fixed split or parent plant IDs. All 640 image hashes were distinct. Grayscale thumbnail correlation ≥ 0.70 across rotations, reflections and small translations linked 19 similar photos into eight groups. We kept each group intact and stratified by crop composition, yielding 480 training, 80 validation and 80 test photos. Independence across dates or farms remains unverified.

## PS-Plant

Livia Scorza, Gytis Bernotas and Alistair McCormick (2019). [Photometric stereo training data set with annotated leaf masks](https://doi.org/10.7488/ds/2514). University of Edinburgh, School of Biological Sciences, Institute of Molecular Plant Sciences. [Data record](https://datashare.ed.ac.uk/items/3c41c27a-6b00-416a-b740-7cf6f2e268bd) · [Deposited end-user license](https://datashare.ed.ac.uk/server/api/core/bitstreams/ae875f5f-2fd6-47ea-a9f7-866ed8687388/content) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

We read processed grayscale and leaf-label PNGs from the training archive. We cropped, resampled, applied simulated field colors and converted mask colors to instance IDs. We used November frames for fitting and held back June frames for a separate evaluation. In one run we composited individual November leaves onto WeedsGalore training plants. The [source inventory](overlap/source.json) records per-frame counts, the [preparation code](overlap/prepare.py) pins SHA-256 values for the two downloaded byte ranges and the [training protocol](overlap/training.md) describes all four fits. These weights inherit the SoyCotton and WeedsGalore lineage of Mixed. The [comparison image](overlap/boundaries.jpg) is a cropped browser overlay on the RGB conversion of WeedsGalore validation tile `2023-06-15_0956` by Celikkan et al. (2025). This adaptation, the four weights and the study data follow the CC BY 4.0 terms above.

## Photographs in the browser

The three examples come from validation partitions. The [maize row](row.png) and [dense weeds](../figures/maize.png) use WeedsGalore tiles `2023-06-06_0463` and `2023-06-15_0956`. We combined the three RGB bands and rounded their values after dividing by 257. The [broad leaves](cotton.png) example uses SoyCotton photograph `134dc001-de71-456f-88e8-28f3a2de2382.jpg` resized to 544 × 408 pixels. We saved these adaptations as PNGs. The browser draws all overlays from the released models. The [Stem links figure](stem/connections.png) captures the browser canvas for the maize row with the predicted masks and landmark overlay. This adaptation of Celikkan et al. (2025) uses the same CC BY 4.0 terms.

## Verify the source archives

The preparation scripts check these SHA-256 digests before decoding the data.

| Source ZIP | SHA-256 |
|---|---|
| [weedsgalore-dataset.zip](https://doidata.gfz.de/weedsgalore_e_celikkan_2024/weedsgalore-dataset.zip) | `5d8395c274d990cd8fbfa728445f65c398be2b5d777bd5145eb9ae5ca4d9b68c` |
| [SoyCotton.zip](https://ndownloader.figshare.com/files/52692680) | `77468a0f5ae6f1a8e21bb80242ddb5007c79e9062276b1358ae056ef359ec770` |

When sharing these materials, credit Konlavach Mengsuwan and the relevant source authors above, retain source links and modification notices, link to [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and describe any further changes. Avoid implying endorsement by any source research group. The files are supplied without warranty.
