# Dataset Audit

Checked on 2026-12-23. Licences were read on each publisher's own page or API. Counts, classes and
sizes marked "measured" come from the downloaded files; everything else is the publisher's figure.

## Summary

| Dataset                                      | Licence                              | Commercial use   | Labels                        | Role                                          |
| -------------------------------------------- | ------------------------------------ | ---------------- | ----------------------------- | --------------------------------------------- |
| Hznu Facade                                  | CC BY 4.0                            | Yes              | Facade parts                  | Train and validate parts                      |
| BFDD                                         | CC BY 4.0                            | Yes              | Stains and other defects      | Train soiling                                 |
| Cracks in the Foundation (CiF)               | CDLA-Permissive-2.0                  | Yes              | Algae, rust, mineral deposits | Train soiling by comparison within each photo |
| Corrosion in Industrial Complexes in Ostrava | CC BY 4.0                            | Yes              | Rust                          | Spare, for a later rust class                 |
| HKUST Building Facade RGB-IR                 | CC BY 4.0                            | Yes              | Hidden hollow areas           | None, no soiling labels                       |
| CMP Facade                                   | CC BY-SA, no version stated          | Yes, share-alike | Facade parts, 12 classes      | Held-out test for parts                       |
| LIB-HSI                                      | CC BY-NC 4.0                         | No               | Materials                     | Blocked for release                           |
| dacl10k                                      | CC BY-NC 4.0                         | No               | Bridge damage, 19 classes     | Blocked for release                           |
| Irregular Facades                            | CC BY-NC-SA 4.0                      | No               | Facade parts, 6 classes       | Blocked for release                           |
| LabelMeFacade                                | Non-commercial research only         | No               | Street scene, 9 classes       | Blocked for release                           |
| eTRIMS                                       | Research purposes only               | No               | Street scene, 8 classes       | Blocked for release                           |
| S2DS                                         | Academic use only, no redistribution | No               | Structural defects            | Blocked for release                           |

No public dataset was found that labels dirt at pixel level across many different buildings.

## Hznu Facade

- Source: https://data.mendeley.com/datasets/k387xkyc5f/1 and
  https://pmc.ncbi.nlm.nih.gov/articles/PMC12361793/
- Archive SHA-256: `877be3d8d7ae678f460f2f7be327a6d044a2509936e829879442b8bc786c5c78`
- 624 photos of buildings in Hangzhou, 380 by camera and 244 by drone (measured). Long side 942 to
  6000 px, median 4096.
- Polygons, not masks. Labels were first drawn by SegFormer and Grounded-SAM, then corrected by hand.

| Class      | Images | Polygons | Mean area |
| ---------- | ------ | -------- | --------- |
| building   | 624    | 960      | 45.2%     |
| window     | 624    | 43,519   | 16.0%     |
| sky        | 604    | 837      | 19.2%     |
| tree       | 489    | 1,952    | 7.5%      |
| door       | 193    | 554      | 0.8%      |
| car        | 111    | 451      | 0.3%      |
| unlabelled |        |          | 11.0%     |

Points the loader must handle:

- 77 photos are stored rotated while their labels are upright. Applying the EXIF orientation fixes
  them; ignoring it misplaces every label without raising an error.
- `c_0310` does not match its labels even after rotation. Exclude it.
- `c_0134` contains one polygon with the undefined class "56".
- The archive holds a second, perspective-corrected copy of the same 624 photos. Only the original copy
  is used.
- 45 pairs of photos show the same building. They are found by matching image features and kept on one
  side of the split.
- "Window" includes the frame. There is no trim, sill, cornice or balcony class.
- The authors blacked out neighbouring buildings in 118 photos, 4.1% of all pixels. These pixels are ignored.
- Ground was never labelled. Large unlabelled areas that reach the bottom edge become background. In a
  sample of 35 such areas, most were road, fences or parking and a few were unclear. Other gaps are ignored.

## BFDD

- Source: https://data.mendeley.com/datasets/9ych7czvyg/1
- Archive SHA-256: `43d06305bf3c913f59d52c3ffa10caa0e129b668b7b3c9d8f80d619c6e6e8a7a`, matching the
  publisher's value.
- 838 aligned RGB and infrared pairs at 640x512 (measured). The page says 788.
- Drone view, close range. All images come from four evenings, 24 to 28 June 2025. A gap of more than 15
  minutes between photos separates them into five flights. The buildings share one style and one finish,
  painted render.

The archive has no class key, and the IDs do not follow the order in the description. The names below
were inferred from overlays and from how each area differs from its surroundings.

| ID  | Inferred class               | Images | Pixels | Evidence                                        |
| --- | ---------------------------- | ------ | ------ | ----------------------------------------------- |
| 0   | background                   | 838    | 91.96% |                                                 |
| 1   | crack                        | 833    | 1.70%  | thin dark lines                                 |
| 2   | erosion or whitish run marks | 188    | 0.59%  | lighter than surroundings in 91% of images      |
| 3   | hollow area                  | 383    | 1.11%  | warmest class in infrared                       |
| 4   | peeling                      | 584    | 2.15%  | exposed base layer, much darker, 96% of images  |
| 5   | stain                        | 472    | 2.49%  | dark streaks and mould, darker in 80% of images |

**Label consistency.** Neighbouring photos that overlap by at least 30% were aligned, and their labels
compared on the shared area (391 pairs).

| Class       | Pixels labelled again in the other photo, within 5 px | Overlap IoU |
| ----------- | ----------------------------------------------------- | ----------- |
| crack       | 87%                                                   | 0.38        |
| ID 2        | 89%                                                   | 0.71        |
| hollow area | 88%                                                   | 0.64        |
| peeling     | 91%                                                   | 0.73        |
| **stain**   | **75%**                                               | **0.48**    |

Stains are the least consistent class, and visible dirt is sometimes left unlabelled. A model scored
against these labels will look worse than it is, and one trained on them will learn some dirt as clean.

**One name per place.** Every pixel has a single class, so black growth on peeling paint is labelled as peeling
only. An area that is marked as dirty but labelled as damage is therefore not always a mistake.

**Split.** The published split (686 train, 152 test) avoids direct overlap, but photos from the same flights
are on both sides, so it does not test new buildings. This project splits by flight instead:

| Flight          | Photos | Split |
| --------------- | ------ | ----- |
| 24 June         | 313    | train |
| 25 June, first  | 167    | train |
| 25 June, second | 90     | val   |
| 28 June         | 44     | val   |
| 26 June         | 224    | test  |

The same walls were photographed on 25 and 26 June: 23 pairs match across the two days. The 13 training
photos involved are left out, so no wall in the test set was seen in training.

## Cracks in the Foundation (CiF)

- Source: https://huggingface.co/datasets/ibm-research/cif-dataset and https://arxiv.org/abs/2605.18413
- 12,896 images, mostly bridges and other concrete structures, by drone, phone and camera. Mean 16.7 MP,
  123 GB in full. This project uses 93 of the 342 files, 14.7 GB, chosen for soiling labels per gigabyte.
- IDs: 1 algae, 2 crack, 3 net-crack, 4 crack with mineral deposits, 5 rust, 6 spalling.
- Site and structure are recorded for part of the set, which allows grouping.
- 120 annotations were read and 11 images inspected. The labelled areas are good, but dark staining and
  dirt streaks are not labelled at all. Unlabelled pixels must be ignored, never treated as clean.
- The published splits share bridges, and image IDs repeat between splits. Whole source collections are
  assigned to one split instead: Trafikverket and Trafikverket R11/R12 are the test set (160 photos), both
  Defects in the wild collections are for validation (82), and the rest is for training (2,227).
- The licence places no conditions on trained models.

**Dirt without clean areas.** Because nothing in these photos is labelled as clean, using the marks as ordinary
labels teaches a model that such photos are dirty everywhere. Training therefore only asks that marked dirt
looks dirtier than the rest of its own photo. Three runs of 4,000 steps show the difference:

| Use of CiF in training     | Marked dirt rated above the rest of its photo, on 82 unseen photos | Wall called dirty in 75 unseen Hangzhou photos |
| -------------------------- | ------------------------------------------------------------------ | ---------------------------------------------- |
| Not used                   | 62%                                                                | 3.1%                                           |
| Ordinary labels            | 72%                                                                | 39.2%                                          |
| Compared within each photo | 89%                                                                | 3.7%                                           |

## CMP Facade

- Source: https://cmp.felk.cvut.cz/~tylecr1/facade/
- SHA-256: base `5cff59b2156dad44e00777ee43960357b44c1522bd2f8701e52bc6026305a29a`, extended
  `071c16c53732bb19f2d5ee294af4507b3e2ff0244909cdccad755fc51a57130b`
- 378 base and 228 extended images, rectified, ground view, up to 1024 px (measured).
- IDs: 1 background, 2 facade, 3 window, 4 door, 5 cornice, 6 sill, 7 balcony, 8 blind, 9 deco,
  10 molding, 11 pillar, 12 shop. No building IDs. 15 pairs show the same building.
- The whole set is held out, to test facade parts in other countries and styles than the training data.
- Each photo has one labelled facade. Neighbouring buildings are labelled as background, which contradicts the
  training labels, so nothing outside the labelled facade is scored. Balconies, blinds and shop fronts are left
  out as well, because the training labels treat them differently.
- Mirrors that state MIT or CC0 contradict the source, which says CC BY-SA.
- Creative Commons says that following the ShareAlike condition would require publicly shared models
  built on such content to use the same licence:
  https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/

## HKUST Building Facade RGB-IR

- Source: https://doi.org/10.14711/dataset/BEC8FI
- Published MD5 values match for `Labels.zip` and `VIS-ALIGN.zip`.
- 1,028 aligned pairs at 640x512 from a drone, showing a small number of tiled walls (measured).
- Masks are binary and mark hollow areas that cannot be seen in ordinary photos.

## Corrosion in Industrial Complexes in Ostrava

- Source: https://zenodo.org/records/11235637, MD5 matches.
- 105 images at 2048x2048 with binary corrosion masks. Industrial steel, not facades.

## Not Usable

- **Two Zenodo bridge sets** (19268973 and 22929277) state CC BY 4.0. The second says it is derived from
  dacl10k, and the first uses dacl10k's class names. dacl10k is CC BY-NC 4.0, so neither is treated as
  cleared for commercial use.
- **CUBIT-CW**: no public download found.
- **CUBIT-Det, CUBIT-InSeg**: CC BY 4.0, but no stain class.
- **HFDD** (Saint-Jean-du-Baly church) and **MBDD2025**: CC BY 4.0, but boxes only, no masks.
- **BD3**: whole-image labels only.
- **Texture2LoD3**: CC BY 4.0 stated, but built on Google Street View images.
