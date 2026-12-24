# Licence of the Trained Weights

The model files attached to the releases of this project (`facadeseg-rt-*.onnx`) are licensed under the
[Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/legalcode)
(CC BY 4.0).

Copyright (c) 2026 Sourabh Pardeshi

You may use, change and share them, also commercially. When you share them or something made from them, say so,
link to the licence, say what you changed, and give this credit:

> FacadeSeg-RT by Sourabh Pardeshi, https://github.com/PardeshiSourabh/facadeseg-rt, trained on:
>
> - Hznu Facade by Shuchang Xu, Fan Wu, Junjie Cheng and Wenzhen Yang, https://doi.org/10.1016/j.dib.2025.111950,
>   CC BY 4.0
> - BFDD by Lai Wei, Hong Huang, Xiang Nie and Qian Wang, https://doi.org/10.17632/9ych7czvyg.1, CC BY 4.0
> - Cracks in the Foundation by Nicola Farronato and others, https://arxiv.org/abs/2605.18413,
>   CDLA-Permissive-2.0

The encoder started from `mobilenetv3_large_100.ra_in1k` by Ross Wightman, licensed under
[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) and trained on ImageNet-1k. Part of the training labels
came from a larger network trained on the same datasets, which uses the DINOv2 ViT-B/14 encoder by Meta AI, also
under Apache-2.0.

The weights come without any warranty. The code in this repository has its own licence, [MIT](LICENSE).
