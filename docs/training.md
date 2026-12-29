# Train Your Own

You need an NVIDIA graphics card with 8 GB of memory, 16 GB of main memory and 40 GB of free disk space.

## Set Up

```sh
git clone https://github.com/PardeshiSourabh/facadeseg-rt
cd facadeseg-rt
uv sync --extra gpu --extra train
```

## Download the Data

```sh
uv run facadeseg-rt prepare hznu bfdd cif cmp
```

This downloads each dataset from its publisher, checks every file against a stored hash, converts it, looks for
photos that repeat between training and testing, and writes a sheet of labelled examples to `data/reports`.

## Train and Export

```sh
uv run facadeseg-rt train --config configs/train/teacher.toml
uv run facadeseg-rt train --config configs/train/small.toml
uv run facadeseg-rt export --checkpoint runs/small/best.pt --out facadeseg-rt.onnx --version 0.1.0
```

Every dataset labels either parts or dirt, never both. A small network that learns from the labels alone gets
worse at whatever that kind of photo has no labels for: on close photos of dirty wall, it stops recognising the
wall. So a larger network, the teacher, learns first. The small network then learns from the labels and also
imitates the teacher's answer for every pixel. Missing labels stay missing, and are never taken for "clean".

Training writes a checkpoint after every check, so `--resume` continues an interrupted run. It stops by itself
when the validation score no longer improves. The export sets the confidence and the dirt thresholds on
validation photos, then compares the exported model with the original on held-out photos and refuses to finish if
they disagree.

## Test

```sh
uv run facadeseg-rt evaluate hznu bfdd cif cmp --weights facadeseg-rt.onnx --out results.json
```

## What Was Tried

These scores are from the validation photos, on which every choice was made. The first three networks trained for
12,000 steps, the released one for 8,000.

| Network                                             | Dirt, average precision (BFDD) | Dirt on bridges, ranking (CiF) | Facade parts, mean overlap (Hznu) | Dirty wall recognised as wall |
| --------------------------------------------------- | ------------------------------ | ------------------------------ | --------------------------------- | ----------------------------- |
| Small, learning from the labels only                | 0.41                           | 90%                            | 0.77                              | 73%                           |
| Small, with the teacher's answers stored beforehand | 0.39                           | 90%                            | 0.75                              | 98%                           |
| PIDNet-S, the same way                              | 0.38                           | 84%                            | 0.77                              | 99%                           |
| **Small, imitating the teacher (released)**         | **0.42**                       | **89%**                        | **0.76**                          | **99.6%**                     |
| Teacher                                             | 0.42                           | 87%                            | 0.80                              | 98%                           |

PIDNet-S is a published network for real-time video. It has 7.9 million parameters, the small network 3.3 million.
A change of the random seed alone was not measured, so differences of 0.01 or 0.02 may mean nothing.
[training.json](results/training.json) records the settings, data and software of the two networks behind the release.

## Use Your Own Photos

1. Add the dataset to `configs/datasets.toml` with its licence. On the `releasable` track, training stops if a
   licence does not allow the finished model to be shared or used commercially.
2. Write a function in `src/facadeseg_rt/data/adapters.py` that yields each photo with its labels. Use 255 for
   anything nobody labelled. A photo without dirt labels is unknown, not clean.
3. Give every photo a building or flight as its group, so that one building never ends up in both training and
   testing.
4. Add the dataset to a config in `configs/train`.
