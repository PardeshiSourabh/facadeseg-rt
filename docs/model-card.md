# Model Card

## What It Is

One network with two answers for every pixel of a photo: which part of the facade it shows, and how likely it
is to be dirty.

| | |
|---|---|
| Version | 0.1.0 |
| Network | MobileNetV3-Large with a small decoder, 3.3 million parameters |
| Input | Photo or video frame, scaled to 1024 pixels on the long side |
| Parts | Wall, window, door, obstruction (trees and cars), background |
| Dirt | Likelihood from 0 to 1, with a threshold for "dirty" and one for "looks clean" |
| File | ONNX, with its version, licence, datasets and thresholds stored inside |

## What It Is For

Finding and ranking dirty wall in close drone photos and video. The photos it learned dirt from show one storey
or less. A person decides what to clean.

## What It Is Not For

- Structural safety. Cracks and damage are not reported.
- Proof of cleaning, or comparing a facade before and after.
- Dirt on glass. No public dataset labels it, so windows are shown but not judged.
- Flight control or obstacle avoidance.

## What It Learned From

| Dataset | Teaches | Photos | Licence |
|---|---|---|---|
| Hznu Facade | Facade parts, on whole buildings in Hangzhou | 436 | CC BY 4.0 |
| BFDD | Dirt, on close-up drone photos of painted and rendered walls | 467 | CC BY 4.0 |
| Cracks in the Foundation | More kinds of dirt: algae, rust and mineral deposits on concrete structures | 2,227 | CDLA-Permissive-2.0 |

Each dataset labels one task. For the other one the network imitated a larger network, trained on the same photos,
that uses the frozen DINOv2 ViT-B/14 encoder (Apache-2.0). The released network started from weights trained on
ImageNet-1k (Apache-2.0).
[The dataset audit](dataset-audit.md) covers licences, label quality and how photos of the same building were
kept out of the test set.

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

[All results](results/README.md) are broken down by part and dataset.

## Known Weaknesses

- **Dirt and damage look alike to it.** Peeling paint and wall worn away by water are often marked as dirty. Some
  of these places are dirty as well, but the labels give every place only one name, so nobody can say how many.
- **Dirt labels are incomplete.** The people who labelled BFDD left out some dirt that is plainly visible, and
  overlapping photos agree with each other only to 0.48. The model learned some of that inconsistency.
- **Doors are its weakest part.** In Hangzhou about half of the area it marks as a door is something else, and in
  other countries it misses more than half of the door area. There, Grounding DINO with SAM 2.1 is better at facade
  parts overall.
- **Few buildings, one kind of wall.** The dirt on walls comes from four evenings of flights around similar
  buildings. Brick, stone, tiles and metal were never labelled for dirt.
- **Dirt on whole buildings from far away** was never tested, because no public dataset labels it. On such photos
  the model rarely says "dirty" and often says "look closer".

## Settings

"Dirty" starts where 2% of clean wall in the validation photos would be marked by mistake. "Looks clean" ends
where 15% of the dirty wall would be missed. Everything between the two is shown as needing a closer look, and
so is a place that looks dirty while the facade part itself is uncertain.

## Licence

The weights are under [CC BY 4.0](../LICENSE-WEIGHTS.md), the licence of the data they were trained on. That file
has the credit to give when you share them. The code has its own [MIT licence](../LICENSE).
