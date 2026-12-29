# Third-party credits

The MIT licence in `LICENSE` covers the code in this repository. It does not cover the datasets or the
trained weights. `LICENSE-WEIGHTS.md` has the terms of the weights, which are also stored in each model file.

## Datasets

`docs/media` and the website show some photos of Hznu Facade and BFDD with labels and results drawn on them.
Nothing else is redistributed. `facadeseg-rt prepare` downloads the datasets from their publishers.
`docs/dataset-audit.md` records how each licence was checked.

| Dataset                                                                              | Licence                                                   | Used for                          | Changes made                                                  |
| ------------------------------------------------------------------------------------ | --------------------------------------------------------- | --------------------------------- | ------------------------------------------------------------- |
| [Hznu Facade](https://data.mendeley.com/datasets/k387xkyc5f/1)                       | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Training and testing facade parts | Resized; polygons drawn as masks and merged into five classes |
| [BFDD](https://data.mendeley.com/datasets/9ych7czvyg/1)                              | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Training and testing soiling      | Stain labels kept; other defects ignored                      |
| [Cracks in the Foundation](https://huggingface.co/datasets/ibm-research/cif-dataset) | [CDLA-Permissive-2.0](https://cdla.dev/permissive-2-0/)   | Training and testing soiling      | Subset, resized; algae, rust and mineral labels kept          |
| [CMP Facade Database](https://cmp.felk.cvut.cz/~tylecr1/facade/)                     | CC BY-SA                                                  | Testing facade parts only         | Twelve classes merged into four                               |

Please cite the original authors when you use a model trained on their data:

- Shuchang Xu, Fan Wu, Junjie Cheng, Wenzhen Yang. High resolution building facade dataset for facade
  elements parsing. _Data in Brief_ 62, 111950 (2025). https://doi.org/10.1016/j.dib.2025.111950
- Lai Wei, Hong Huang, Xiang Nie, Qian Wang. BFDD: A Pixel-Level Aligned RGB-IR Image Dataset for Building
  Facade Defect Segmentation. Mendeley Data, V1 (2026). https://doi.org/10.17632/9ych7czvyg.1
- Nicola Farronato et al. Cracks in the Foundation: A Civil Infrastructure Dataset to Challenge Vision
  Foundation Models. arXiv:2605.18413 (2026). https://arxiv.org/abs/2605.18413
- Radim Tylecek, Radim Sara. Spatial Pattern Templates for Recognition of Objects with Regular Structure.
  GCPR 2013.

## Video

| Video                                                                                                                                                            | Licence                                                       | Used for                | Changes made      |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- | ----------------------- | ----------------- |
| [Bhimganj High School-Drone Shot](https://commons.wikimedia.org/wiki/File:Bhimganj_High_School-Drone_Shot.webm) by MD Abu Siyam                                  | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)     | Speed and flicker tests | Not redistributed |
| [Templo de San José, Aguascalientes, desde un dron](https://commons.wikimedia.org/wiki/File:Templo_de_San_José,_Aguascalientes,_desde_un_dron.webm) by Luisalvaz | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | Speed and flicker tests | Not redistributed |

## Pretrained weights

| Weights                                                                                                                               | Licence    | Used for                              |
| ------------------------------------------------------------------------------------------------------------------------------------- | ---------- | ------------------------------------- |
| [`mobilenetv3_large_100.ra_in1k`](https://huggingface.co/timm/mobilenetv3_large_100.ra_in1k) by Ross Wightman, trained on ImageNet-1k | Apache-2.0 | Starting point of the encoder         |
| [DINOv2 ViT-B/14](https://huggingface.co/timm/vit_base_patch14_dinov2.lvd142m) by Meta AI                                             | Apache-2.0 | Frozen encoder of the teacher network |

Used only to compare results, never to train or to label: [CLIPSeg](https://huggingface.co/CIDAS/clipseg-rd64-refined),
[Grounding DINO tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) and
[SAM 2.1 small](https://huggingface.co/facebook/sam2.1-hiera-small), all Apache-2.0.

## Software

`facadeseg-rt predict` uses ONNX Runtime (MIT), OpenCV (Apache-2.0), NumPy (BSD-3-Clause) and Pillow
(MIT-CMU). OpenCV's published wheels include FFmpeg under the LGPL-2.1. Training also uses PyTorch
(BSD-3-Clause), timm (Apache-2.0), ONNX (Apache-2.0) and PyArrow (Apache-2.0). They are installed as
separate packages.

The web app is built from Next.js, React, Radix UI and ONNX Runtime Web, all under the MIT licence, and serves
the IBM Plex Sans font under the [OFL-1.1](https://openfontlicense.org/). Next.js also installs sharp, which
includes libvips under the LGPL-3.0. The finished site neither uses nor contains it.
