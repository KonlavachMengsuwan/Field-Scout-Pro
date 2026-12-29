# Sources, image credits and reuse

Field Scout Pro is a research project by Konlavach Mengsuwan. This public companion contains application code, the two Detail training pipelines, analysis scripts, anonymized counts, visual examples and documentation. No general license has been assigned to the original project material here. Public access alone does not grant permission to redistribute that material. The specific licenses below continue to apply to third-party material.

## Images included in this repository

**README banner.** [Field Scout Pro](../figures/field-scout-pro.jpg) places a cropped PhenoBench plant detection view beside a circular CropAndWeedAndLeaf close-up with 12 predicted leaf masks. These are two different photographs. The banner adds typography, a botanical symbol and a link to the demo. This composition and the photo adaptations follow [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The credits for each photograph follow below.

**Field example.** The photo comes from the PhenoBench v1.1 validation split, `05-15_00114_P0030943.png`. The app displayed a resized original, plant and leaf boxes, semantic and instance masks, and parent links. We captured those displays as JPEGs. This credit covers `figures/field.jpg`, `plants.jpg`, `leaves.jpg`, `sem.jpg`, `pan.jpg`, `leaf.jpg`, `hier.jpg`, `agn.jpg` and the image in `workspace.jpg`. It also covers the field panels in the poster and interactive page.

Jan Weyler, Federico Magistri, Elias Marks, Yue Linn Chong, Matteo Sodano, Gianmarco Roggiolani, Nived Chebrolu, Cyrill Stachniss and Jens Behley. [PhenoBench — A Large Dataset and Benchmarks for Semantic Image Interpretation in the Agricultural Domain](https://www.phenobench.org/dataset.html), 2023 preprint. The v1.1 archive README supplied with this copy specifies [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The current website lists [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We use the archived attribution, noncommercial and share-alike terms for the illustrated photo and its adaptations here. For another use, consult the provider about the terms for your copy.

**Weed example.** The close-up is `vwg-0055-0023-007.jpg` from [CropAndWeedAndLeaf v1.0](https://doi.org/10.5281/zenodo.20116408), Robert Martinko, Daniel Steininger, Andreas Trondl and Julia Simon, © AIT Austrian Institute of Technology 2026. The browser resized the photo and generated a predicted leaf overlay. This credit covers `figures/amaranth.jpg`, `figures/amaranth-leaves.jpg` and the corresponding interactive and poster panels. The photo and adaptations are available under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Related work by Martinko et al. is [ReLeaf, Benchmarking Leaf Segmentation across Domains and Species](https://doi.org/10.48550/arXiv.2605.03784), CVPR Workshops 2026.

The overlays are model outputs. Neither dataset provider endorses these results. Reusers of the illustrated photographs must preserve the credits, indicate changes and follow the relevant license terms. The photo credits do not apply to unrelated program code.

## Field measurements

Daniel Steininger, Andreas Trondl, Gerardus Croonen, Julia Simon and Verena Widhalm. [The CropAndWeed Dataset, A Multi-Modal Learning Approach for Efficient Crop and Weed Manipulation](https://github.com/cropandweed/cropandweed-dataset), WACV 2023. AIT's [dataset agreement](https://raw.githubusercontent.com/cropandweed/cropandweed-dataset/main/LICENCE) references the Apron Dataset. It restricts commercial uses, including derivative works, and prohibits redistribution of the data and modified data. It permits abstract derivatives that do not allow reconstruction of the source dataset.

The released comparison uses anonymous photo and session numbers, counts and summary statistics. It omits the original CropAndWeed photographs, boxes, masks, filenames, capture metadata and model predictions with coordinates. The two licensed example photos above come from separate releases. They are outside the paired field comparison.

## Models and dependencies

- [Ultralytics YOLO](https://www.ultralytics.com/license) describes AGPL-3.0 and enterprise licensing for its software and trained models. See the [license for version 8.3.228](https://github.com/ultralytics/ultralytics/blob/v8.3.228/LICENSE), especially sections 10 and 12 on additional restrictions and conflicting obligations.
- [DINOv2](https://github.com/facebookresearch/dinov2#license) provides the original ViT-S/14 features under Apache-2.0. Trained classifiers also depend on their training data.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) uses the MIT license. The local builders retain license texts from the supplied kit.

The public files contain no vendor runtime binaries, checkpoints, ONNX models or all-in-one inference build. Compatibility between the noncommercial conditions on data derivatives and the licensing terms for distributing trained YOLO models has not been established. The kit loader runs locally and expects the user's own authorized copy. Review the applicable terms before redistributing models, publishing a built application, hosting inference or using the system commercially.
