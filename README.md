# FacadeSeg-RT

Shows drone crews where a building facade is dirty, on which part, and in what order to clean it.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/demo-still.jpg">
  <img src="docs/media/demo.webp" width="968" alt="Drone photos of a roof edge appear one by one, each above its result. Dirty wall is red and wall that needs a closer look is amber. Beside them, a sheet with all photos fills up until the dirty areas are numbered by where to clean first.">
</picture>

Real output of version 0.1.0 on 22 photos from a drone flight that was not used for training, made on a desktop
with an NVIDIA RTX 4070 Ti SUPER and shown at three photos per second. There is also a
[still picture](docs/media/demo-still.jpg). The photos are from
[BFDD](https://data.mendeley.com/datasets/9ych7czvyg/1) by Lai Wei, Hong Huang, Xiang Nie and Qian Wang,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Quickstart

You need Python 3.11 or newer on Linux or Windows.

```sh
pip install "facadeseg-rt[cpu] @ https://github.com/PardeshiSourabh/facadeseg-rt/releases/download/v0.1.0/facadeseg_rt-0.1.0-py3-none-any.whl"
facadeseg-rt predict photo.jpg --out results
```

The first run downloads the model (13 MB) and checks it. Your photos stay on your computer. The command
prints one line and writes four files:

```text
photo.jpg: 7.1% of the walls and doors is dirty, 12.6% needs a closer look
Results are in results
```

`predict` also takes a video or a folder. On a computer with an NVIDIA graphics card, write `[gpu]` instead of
`[cpu]` in the first line.

To plan a cleaning job, give a drone video or a folder of photos to `inspect`:

```sh
facadeseg-rt inspect flight.mp4 --out plan
```

It joins pictures that overlap into a map of the facade, puts the others beside it, numbers the dirty areas and
ranks them by how large and how dirty they are. `plan/cleaning_list.csv` opens in any spreadsheet. Fly along the
wall, so that every photo shows at least a third of the one before.

## What the Result Means

![A photo of a roof edge with rust streaks, beside its result](docs/media/result.jpg)

| Colour | Meaning |
|---|---|
| Blue | Window. Shown so that you can find your way, but not judged for dirt. |
| Red | Dirty wall or door |
| Amber | The model cannot tell. Look closer before you decide. |
| No colour | Wall that looks clean, or something that is not part of the facade |

The model marks what it cannot tell instead of guessing. `photo.json` holds the same information for other
programs, in a [versioned format](src/facadeseg_rt/schema/report-1.0.json).

## Results

<!-- table summary -->

All photos show buildings or flights that were not used for training. Overlap is the shared area divided by the combined area of answer and label, so 1.00 is a perfect match. The last column is what you get by always giving the most common answer.

| Measured on held-out photos | FacadeSeg-RT | Grounding DINO + SAM 2.1 | CLIPSeg | Constant answer |
| --- | --- | --- | --- | --- |
| Facade parts in Hangzhou (Hznu Facade), mean overlap (mIoU) | 0.76 | 0.63 | 0.58 | 0.10 |
| Facade parts in other countries (CMP), mean overlap (mIoU) | 0.59 | 0.63 | 0.51 | 0.27 |
| Labelled dirt found (BFDD) when 2% of clean wall is flagged (recall) | 48% | 5% | 8% | 2% |
| Dirt (BFDD), overlap with the label (IoU). Two labels of one place reach 0.48 | 0.24 | 0.03 | 0.04 | 0.00 |

<!-- end table -->

In other countries, Grounding DINO with SAM 2.1 is better at facade parts, mostly because it recognises more doors.
FacadeSeg-RT has only seen labelled doors from one city. [All results](docs/results/README.md) include each facade
part, calibration and the failures.

### Speed

With a graphics card, Full HD video keeps up with a camera that delivers 30 frames per second. 4K video also
averages about 30, but its slower frames take longer than the 33 ms between two camera frames, so a live 4K camera
loses about a third of its frames. In a recorded video every frame is processed.

<!-- table speed-outcome -->

Time from reading a video frame to the finished picture, in milliseconds. A camera at 30 frames per second leaves 33 ms for each. Measured on a desktop with NVIDIA GeForce RTX 4070 Ti SUPER and AMD Ryzen 5 7600X 6-Core Processor, with a browser and an editor open, not on a drone. At the pace of such a camera, the graphics card skipped 1% of the frames of 1920 x 1080 and 31% of the frames of 3840 x 2160.

| Video | Runs on | Frames per second | Typical frame (p50) | 95% of frames within (p95) |
| --- | --- | --- | --- | --- |
| 1920 x 1080 | Processor | 8 | 123.1 | 144.9 |
| 1920 x 1080 | Graphics card | 48 | 20.1 | 30.1 |
| 1920 x 1080 | Graphics card, TensorRT | 54 | 18.1 | 23.2 |
| 3840 x 2160 | Graphics card | 29 | 34.0 | 43.5 |
| 3840 x 2160 | Graphics card, TensorRT | 31 | 31.7 | 38.7 |

<!-- end table -->

## Limits

- **It cannot tell dirt from damage.** Peeling paint and wall worn away by water are often marked as dirty.
  [The results](docs/results/README.md#what-a-user-sees) show how often. Look at an area before you wash it.
- **Dirt was learned from a few similar buildings** with painted and rendered walls, photographed from close by on
  four evenings. Expect worse results on brick, stone and tiles.
- **Doors are often missed or mistaken**, above all outside Hangzhou, where facade parts were learned.
- **Fly close.** The photos it learned dirt from show one storey or less. How well it finds dirt on a whole
  building seen from across the street is not known, because no public dataset labels it.
- **Dirt on glass is not judged**, because no public dataset labels it.
- **Cracks and damage are not reported.** This is not a structural inspection.
- **Areas are shares of the facade**, not square metres, because a photo does not show its scale.
- **No drone computer has been measured yet.** The speeds above come from a desktop.

The photos below were chosen by rank, not by eye: the best tenth, the middle and the worst tenth of the test
photos that contain labelled dirt. Dark areas are damage. On the right they are shown where the model took them for
dirt.

![Three test photos beside the published label and the model's answer](docs/media/examples.jpg)

## How It Works

```mermaid
flowchart LR
  A[Photo or video frame] --> B[Network]
  B --> C[Facade part of every pixel]
  B --> D[How dirty every pixel looks]
  C --> E[Dirty wall and door]
  D --> E
  E --> F[Facade map]
  F --> G[Ranked cleaning list]
```

One small network (MobileNetV3) reads the picture once and gives two answers for every pixel, because dirt
sits on top of a material. Its confidence is adjusted on photos kept apart from training, so that 70% sure is
right about 70% of the time, at least on buildings like those it learned from. In a video, answers are smoothed
over time so that they do not flicker.

## Use It from Python

```python
from facadeseg_rt import FacadeSegmenter

result = FacadeSegmenter().predict("photo.jpg")
print(result.report["summary"]["soiled_share"])
```

## Train Your Own

[docs/training.md](docs/training.md) covers downloading the datasets, training, testing and exporting. The run
stops if a dataset's licence does not allow the result to be shared.

## Licence and Credits

The code is under the [MIT licence](LICENSE). The model is under [CC BY 4.0](LICENSE-WEIGHTS.md), because of the
data it learned from. The [model card](docs/model-card.md) says more about it, and
[THIRD_PARTY.md](THIRD_PARTY.md) credits every dataset and component.
