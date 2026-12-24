# Phase 1: data check and split

## What the dataset is
Roboflow kinnow dataset, version 2, CC BY 4.0, credit Capstone Team. 558 images, 640x640.

**The classes are visible conditions, not quality grades.** The raw names are Bruised, Fungal,
Healthy-kinnow, Insect attack, Unhealthy-kinnow, black spot, depresion and healthy-kinnow.
This project therefore does not claim to grade quality.

## Problems found

| Problem | Count | What I did |
|---|---|---|
| No validation images | 0 in `valid` | Made a new split |
| Identical files | 5 pairs, 4 across Roboflow's train and test | Grouped them and kept one |
| Augmented copies made before upload | 51 from 14 photos, 6 of them in Roboflow's test | See below |
| Empty label files | 47 | Excluded: I looked at all 47 and every one shows fruit |
| Same class with two spellings | `healthy-kinnow`, 3 boxes | Merged into `Healthy-kinnow` |
| Classes too rare to learn or measure | 8, 1 and 1 boxes | Excluded those 10 images |
| Tiny box, repeated label line | 1 each | Removed the line |

Roboflow's own split leaks, so scores measured on its test set would be too high.

## How copies were found
Images that show the same scene form a group, and a group is never divided between splits. Images join a group if:
1. the files are identical or share an original name;
2. they are `augmented_N_*` files with the same `N`;
3. their file names show they were taken within 20 seconds of each other;
4. SIFT feature matching finds at least 6 points that agree on one geometric transform. Mirrored copies are checked too.

I chose 6 by looking at the pairs from 6 to 37 points: all showed the same fruit or the same tree.
Plain pixel comparison was tried first and could not link the augmented copies to their originals.

**Augmented copies.** The originals of 6 of the 14 source photos were found, so those copies are in
train with their originals. The other 28 copies are excluded, because their original might be in
val or test and we would not know.

## Result

| Split | Images | Groups | Healthy-kinnow | Fungal | Insect attack | Bruised |
|---|---|---|---|---|---|---|
| train | 329 | 186 | 193 | 109 | 115 | 66 |
| val | 72 | 37 | 42 | 25 | 25 | 14 |
| test | 69 | 42 | 42 | 24 | 26 | 14 |

Class columns count boxes. 88 images are excluded, each with a reason in `splits/manifest.csv`.
Running the split twice gave identical files.

## Limits to know about
- **Unlabelled fruit.** In many photos only the main fruit is labelled. The model may be marked wrong
  for finding a real fruit in the background, so precision will look lower than it is.
- **188 images have no time in their name.** For those, only name, file and feature matching apply, so
  two photos of one fruit from very different angles could still be in different splits.
- **Small val and test sets.** Bruised has 14 boxes in each. One box changes its recall by 7 points.
- All photos come from a few days in early 2023, so results may not carry over to other orchards or indoor photos.

## What you need to do
Nothing for this phase. To rebuild `data/`: `python scripts/prepare_data.py`.
The best way to improve the data is to label the background fruit and the 47 unlabelled images in Roboflow.
