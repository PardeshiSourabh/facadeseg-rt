# Changelog

All notable changes are listed here. The project follows [Semantic Versioning](https://semver.org).

## 0.1.0 - 2026-12-24

First release.

- `predict` finds facade parts and dirt in photos, folders and video. It writes a picture, masks and a report.
- `inspect` joins a flight into a map of the facade and ranks the dirty areas for cleaning. Photos that do not
  overlap lie beside each other.
- `prepare`, `train`, `export` and `evaluate` rebuild the model from openly licensed datasets. They stop if a
  licence does not allow sharing the result, or if a building appears in both training and testing.
- `benchmark` times the whole way from a video frame to its result.
- `--device tensorrt` runs the model through TensorRT on NVIDIA hardware.
- The model has 3.3 million parameters and is under CC BY 4.0. The code is under the MIT licence.
