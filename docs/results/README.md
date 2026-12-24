# Results

Every table on this page is written by `python tools/results.py` from the JSON files in this folder, which
come straight from the evaluation. The commands are at the end.

## Results at a Glance

<!-- table summary -->

All photos show buildings or flights that were not used for training. Overlap is the shared area divided by the combined area of answer and label, so 1.00 is a perfect match. The last column is what you get by always giving the most common answer.

| Measured on held-out photos | FacadeSeg-RT | Grounding DINO + SAM 2.1 | CLIPSeg | Constant answer |
| --- | --- | --- | --- | --- |
| Facade parts in Hangzhou (Hznu Facade), mean overlap (mIoU) | 0.76 | 0.63 | 0.58 | 0.10 |
| Facade parts in other countries (CMP), mean overlap (mIoU) | 0.59 | 0.63 | 0.51 | 0.27 |
| Labelled dirt found (BFDD) when 2% of clean wall is flagged (recall) | 48% | 5% | 8% | 2% |
| Dirt (BFDD), overlap with the label (IoU). Two labels of one place reach 0.48 | 0.24 | 0.03 | 0.04 | 0.00 |

<!-- end table -->

## Dirt

### Painted and Rendered Walls

<!-- table soiling -->

224 close-up drone photos from one flight on a day of its own. The labels mark 1.8% of the area as dirt and leave out some dirt that is plainly visible, so part of what counts as a false alarm here is real dirt. Where photos overlap, their labels agree with each other only to 0.48. A model with that overlap would be as good as labelling by hand.

| Measure | FacadeSeg-RT | Grounding DINO + SAM 2.1 | CLIPSeg | Constant answer |
| --- | --- | --- | --- | --- |
| Dirt found when 1% of clean area is flagged (recall) | 36% | 4% | 5% | 1% |
| Dirt found when 2% of clean area is flagged (recall) | 48% | 5% | 8% | 2% |
| Dirt found when 5% of clean area is flagged (recall) | 66% | 11% | 16% | 5% |
| Overlap with the label (IoU) | 0.24 | 0.03 | 0.04 | 0.00 |
| Mean precision over all thresholds (average precision) | 0.36 | 0.04 | 0.05 | 0.02 |
| Chance that a dirty spot is rated dirtier than a clean one (ranking) | 94% | 69% | 70% | 50% |

<!-- end table -->

### What a User Sees

<!-- table shown -->

The same test photos at the settings the model ships with. An area that is neither clearly dirty nor clearly clean is shown as needing a closer look. Damage is left out of all other scores, because the labels do not say whether it is dirty as well. Of the area shown as dirty, 22% is labelled as dirt, 41% as damage and 37% as clean. On whole buildings nobody labelled dirt, so the last two rows show how the model behaves there and not whether it is right.

| Area | Shown as dirty | Shown as needing a closer look | Not marked |
| --- | --- | --- | --- |
| Labelled as dirt | 41% | 33% | 27% |
| Labelled as damage, such as peeling paint, erosion and cracks | 22% | 26% | 52% |
| Labelled as clean | 1% | 6% | 93% |
| Whole buildings in Hangzhou, dirt not labelled | 0.1% | 12.1% | 87.7% |
| Whole buildings in other countries, dirt not labelled | 0.2% | 19.4% | 80.5% |

<!-- end table -->

### Where Label and Model Disagree Most

These are the eight largest areas in the test photos that the model marks as dirty and the label calls clean, at
most one per photo. In the scores above, every one of them counts against the model.

![Eight photos of walls, each with a red frame around an area that the model marks as dirty](../media/disagreements.jpg)

### Concrete Bridges

<!-- table soiling-elsewhere -->

160 photos of algae, rust and mineral deposits. Only some dirt is labelled and nothing is labelled as clean, so the score is how often labelled dirt is rated above the rest of its own photo (ranking).

| Rated by | Ranking |
| --- | --- |
| FacadeSeg-RT | 81% |
| Grounding DINO + SAM 2.1 | 45% |
| CLIPSeg | 45% |
| Guessing | 50% |

<!-- end table -->

## Facade Parts

### Hangzhou

<!-- table parts -->

112 photos. Each one shows a different building. Precision is how much of the marked area is right, recall is how much of the true area was marked, and edges is how much of the outline is in the right place. With other buildings the mean would fall between 0.73 and 0.78 in 19 of 20 cases. Half of the photos score above 0.80, and one in ten scores below 0.62.

| Part | Overlap (IoU) | Precision | Recall | Edges (F1) | Grounding DINO + SAM 2.1, overlap | CLIPSeg, overlap | Constant answer, overlap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Surroundings | 0.92 | 0.97 | 0.94 | 0.53 | 0.85 | 0.88 | 0.00 |
| Wall | 0.86 | 0.93 | 0.92 | 0.75 | 0.75 | 0.73 | 0.48 |
| Window | 0.76 | 0.86 | 0.87 | 0.78 | 0.53 | 0.26 | 0.00 |
| Door | 0.41 | 0.47 | 0.78 | 0.30 | 0.23 | 0.23 | 0.00 |
| In the way | 0.84 | 0.89 | 0.94 | 0.43 | 0.78 | 0.80 | 0.00 |
| Mean | 0.76 |  |  |  | 0.63 | 0.58 | 0.10 |

<!-- end table -->

### Other Countries

<!-- table parts-elsewhere -->

606 photos. FacadeSeg-RT learned from facade parts labelled in Hangzhou only. Precision is how much of the marked area is right, recall is how much of the true area was marked, and edges is how much of the outline is in the right place. With other buildings the mean would fall between 0.57 and 0.60 in 19 of 20 cases. Half of the photos score above 0.64, and one in ten scores below 0.45.

| Part | Overlap (IoU) | Precision | Recall | Edges (F1) | Grounding DINO + SAM 2.1, overlap | CLIPSeg, overlap | Constant answer, overlap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Wall | 0.81 | 0.93 | 0.86 | 0.52 | 0.79 | 0.78 | 0.81 |
| Window | 0.66 | 0.89 | 0.71 | 0.57 | 0.67 | 0.47 | 0.00 |
| Door | 0.29 | 0.53 | 0.39 | 0.17 | 0.44 | 0.28 | 0.00 |
| Mean | 0.59 |  |  |  | 0.63 | 0.51 | 0.27 |

<!-- end table -->

### How Far the Confidence Can Be Trusted

<!-- table coverage -->

Share of pixels with the right part, as the least certain ones are left out. The confidence was adjusted on photos from Hangzhou. There it is off by 0.6 percentage points on average, in other countries by 8.2.

| Pixels kept | Right in Hangzhou | Right in other countries |
| --- | --- | --- |
| 100% | 91.7% | 82.8% |
| 95% | 93.9% | 85.1% |
| 90% | 95.6% | 87.0% |
| 80% | 97.8% | 89.9% |
| 70% | 98.9% | 91.5% |

<!-- end table -->

## The Worst Failures

The three test photos with the lowest overlap for each task, chosen by rank. Their names are in
[source.json](../media/source.json), so that a later version can be tested on the same photos. Dark areas are
damage. On the right they are shown where the model took them for dirt. The photos are from BFDD and Hznu Facade, and
[THIRD_PARTY.md](../../THIRD_PARTY.md) credits the authors.

![The three worst photos for dirt, beside the label and the model's answer](../media/worst-soiling.jpg)

![The three worst photos for facade parts, beside the label and the model's answer](../media/worst-parts.jpg)

## Speed

<!-- table speed -->

Time from reading a video frame to the finished picture, in milliseconds. A camera at 30 frames per second leaves 33 ms for each. Measured on a desktop with NVIDIA GeForce RTX 4070 Ti SUPER and AMD Ryzen 5 7600X 6-Core Processor, with a browser and an editor open, not on a drone.

| Video | Runs on | Frames per second | Typical frame (p50) | 95% of frames within (p95) | Read | Shrink | Network | Smooth | Draw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1920 x 1080 | Processor | 8 | 123.1 | 144.9 | 3.1 | 3.8 | 92.4 | 10.4 | 10.0 |
| 1920 x 1080 | Graphics card | 48 | 20.1 | 30.1 | 1.5 | 1.8 | 9.1 | 3.6 | 3.7 |
| 1920 x 1080 | Graphics card, TensorRT | 54 | 18.1 | 23.2 | 1.5 | 1.8 | 6.8 | 3.5 | 3.7 |
| 3840 x 2160 | Graphics card | 29 | 34.0 | 43.5 | 4.5 | 4.8 | 13.3 | 3.6 | 7.1 |
| 3840 x 2160 | Graphics card, TensorRT | 31 | 31.7 | 38.7 | 4.4 | 4.8 | 10.8 | 3.7 | 7.0 |

<!-- end table -->

### At the Pace of a Camera

<!-- table sustained -->

Frames arrive 30 times per second, as from a camera on a drone. A frame that arrives while the last one is still in work is dropped. Times are in milliseconds, from reading the frame to the finished picture. Same desktop as above.

| Video | Runs on | Minutes | Frames | Dropped | Typical frame (p50) | 95% of frames within (p95) | 99% of frames within (p99) | Mean power | Highest temperature |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1920 x 1080 | Graphics card | 10 | 17,556 | 254 | 23.6 | 28.8 | 33.9 | 40 W | 47 °C |
| 3840 x 2160 | Graphics card | 1 | 1,769 | 550 | 32.6 | 54.3 | 61.0 | 42 W | 44 °C |

<!-- end table -->

### Faster Versions of the Same Model

<!-- table versions -->

The 336 test photos of Hangzhou and of painted walls, compared with the original on the processor. The first two shares say how much of a photo gets the same facade part and the same answer about dirt. Time is for the network alone, on frames of 1024 x 576 pixels. The card changes its clock speed all the time, so the fastest tenth of the runs is compared.

| Version | Same facade part | Same answer about dirt | Largest difference in dirt likelihood | Facade parts, mean overlap (mIoU) | Dirt found when 2% of clean wall is flagged | Time at full clock speed |
| --- | --- | --- | --- | --- | --- | --- |
| Processor | 100.00% | 100.00% | 0.00 | 0.758 | 48.4% | 83.6 ms |
| Graphics card | 99.99% | 99.98% | 0.00 | 0.758 | 48.4% | 5.5 ms |
| Graphics card, TensorRT | 99.96% | 99.88% | 0.03 | 0.758 | 48.5% | 3.0 ms |
| Graphics card, TensorRT, 8-bit | 99.81% | 99.53% | 0.10 | 0.758 | 48.5% | 3.2 ms |

<!-- end table -->

## Flicker in Video

<!-- table steadiness -->

Share of the picture whose answer changes from one frame to the next, although it shows the same spot. The movement of the camera is measured from the picture and taken out first. Smoothing over time is on by default.

| Video | Facade part, each frame alone | Facade part, smoothed | Dirt, each frame alone | Dirt, smoothed |
| --- | --- | --- | --- | --- |
| Church, slow flight | 0.71% | 0.52% | 1.25% | 0.03% |
| School, close flight | 0.37% | 0.27% | 0.41% | 0.01% |

<!-- end table -->

## How These Were Made

The test photos show buildings, flights and structures that appear nowhere in the training data.
[The dataset audit](../dataset-audit.md) explains how that was checked.

The two comparators are off-the-shelf models that find things from a written description. They were given
descriptions such as "window", "dirt stain" and "mold". Their settings and their threshold for dirt were chosen on
the same validation photos as ours. Grounding DINO and SAM drew the first version of the Hangzhou labels, which
people then corrected, so that dataset favours them.

The scores:

```sh
facadeseg-rt prepare hznu bfdd cif cmp
facadeseg-rt evaluate hznu bfdd cif cmp --weights facadeseg-rt-0.1.0.onnx --out docs/results/model.json
facadeseg-rt evaluate hznu bfdd cif cmp --comparator clipseg --out docs/results/clipseg.json
facadeseg-rt evaluate hznu bfdd cif cmp --comparator grounded-sam --out docs/results/grounded-sam.json
```

Speed, with no other heavy program running. [THIRD_PARTY.md](../../THIRD_PARTY.md) links to both videos.
The first two commands were repeated with `--device tensorrt`, and the second one with `--device cpu`:

```sh
facadeseg-rt benchmark school.webm --weights facadeseg-rt-0.1.0.onnx --seconds 60 --out docs/results/speed-4k-cuda.json
facadeseg-rt benchmark san-jose.webm --weights facadeseg-rt-0.1.0.onnx --seconds 60 --out docs/results/speed-hd-cuda.json
facadeseg-rt benchmark san-jose.webm --weights facadeseg-rt-0.1.0.onnx --seconds 600 --live 30 --out docs/results/speed-hd-live.json
facadeseg-rt benchmark school.webm --weights facadeseg-rt-0.1.0.onnx --seconds 60 --live 30 --out docs/results/speed-4k-live.json
```

The faster versions, flicker, pictures and tables:

```sh
python tools/quantize.py --weights facadeseg-rt-0.1.0.onnx --out facadeseg-rt-0.1.0-int8.onnx
python tools/versions.py --weights facadeseg-rt-0.1.0.onnx --eight-bit facadeseg-rt-0.1.0-int8.onnx --out docs/results/versions.json
python tools/steadiness.py school.webm --weights facadeseg-rt-0.1.0.onnx --out docs/results/steadiness-school.json
python tools/steadiness.py san-jose.webm --weights facadeseg-rt-0.1.0.onnx --start 8 --seconds 32 --out docs/results/steadiness-san-jose.json
python tools/make_media.py --weights facadeseg-rt-0.1.0.onnx
python tools/results.py
```
