# Car brand recognition: from web photos to my own phone photos

DSSC5113 Deep Learning, final project, Option A. Alibek Ramazanov (25MD0196), KBTU.

## Research question

How much macro-F1 does a car-brand classifier trained on web photos lose on my own phone
photos taken in Almaty parking lots, and can it tell when it is unsure?

## Hypothesis (written before any training)

1. The fine-tuned ImageNet-pretrained ResNet-18 beats a small CNN trained from scratch on the
   phone test set (higher macro-F1, the 95% CI of the difference above 0).
2. Both models lose macro-F1 on phone photos compared to the web validation split
   (domain drop > 0): phone photos are darker, often taken underground, at odd angles,
   with motion blur.
3. Photos where the brand badge is not visible are harder than photos where it is visible.
4. Temperature scaling fitted on web validation data lowers ECE on validation, but helps less
   on phone photos, because the shift changes how confidence relates to accuracy.

## Classes

`changan`, `hyundai`, `kia`, `lexus`, `toyota` (5 brands, the most frequent ones in my photos).

## Data

### Test set: my own phone photos (`data/test_own/`)

* Taken by me with an iPhone in Almaty, December 2026: underground parking lots and streets,
  day and night. **225 photos of 149 different cars**:

  | brand | photos | cars |
  |---|---|---|
  | changan | 44 | 26 |
  | hyundai | 44 | 36 |
  | kia | 45 | 30 |
  | lexus | 45 | 19 |
  | toyota | 47 | 38 | Pushed to this repository **before any model was trained** and never changed
  afterwards (see the commit history).
* `images/`: copies resized to 1024 px, EXIF/GPS removed, licence plates blurred
  (`prepare_test.py`). The original files with metadata are kept offline and shown at the defense;
  column `original` links each copy to its original file.
* `labels.csv`: one row per photo.

| column | meaning |
|---|---|
| `file` | image in `images/` |
| `original` | original iPhone file name |
| `brand` | label, one of the 5 classes |
| `car_id` | one id per physical car; two photos of the same car share it |
| `view` | `front34`, `side`, `rear34`, `front`, `rear` |
| `light` | `day` (outside, daylight), `night` (outside, dark), `indoor` (underground parking) |
| `badge_visible` | `1` if the brand logo is readable in the photo, else `0` |

### Labelling rules

* The brand is checked **in person by the badge on the car at the moment of shooting**.
  The badge does not need to be visible in the photo itself.
* If I could not check the brand, the photo is not used. I do not guess.
* If two cars are in the photo, the label is the main car (centred, largest).
  If it is not clear which car is the main one, the photo is not used.
* Rebadged or tuned cars with another brand's badge: not used.
* **Removed:** photos with very strong motion blur where neither the body shape nor the
  head/tail lights can be seen (failed shots, e.g. camera shake).
* **Kept:** darkness, glare, moderate blur, partial occlusion, unusual angles. These are the
  distribution shift this project studies, so removing them would make the test set too easy.
  Example kept: a moderately blurred black sedan from the rear, where body shape and tail
  lights are clear (`view=rear34`, `light=indoor`, `badge_visible=0`).
* Brands with fewer than ~25 photos in my collection were dropped from the test set entirely
  (`prepare_test.py keep ...`), before training.

### Training and validation: Wikimedia Commons (`data/web/metadata.csv`)

* Images from Wikimedia Commons categories of modern models of each brand
  (`scrape_commons.py`), only free licences (CC0, CC BY, CC BY-SA, public domain).
  Every image's source URL, title and licence are in `metadata.csv`. The images themselves are
  not in the repository; `python scrape_commons.py download` recreates them.
* Exact duplicates removed by SHA-1. Near-duplicates: photos by the same uploader on the same day
  (usually the same car) form one `group`, and a whole group goes either to `train` or to `val`
  (`val` = groups whose CRC32 hash mod 5 is 0, ~20%).
* No synthetic data is used.

## Leakage checks

* Test photos are mine and taken in Almaty; training photos come only from Commons, so the
  same file cannot be in both.
* Train/val split by group (same uploader + same day), so the same car is not in both.
* All choices (epochs, learning rate, temperature, abstain threshold) are made on validation
  data. The test set is predicted once, at the end (`python predict.py testset`).

## How to reproduce

```
pip install -r requirements.txt
python scrape_commons.py download
python train.py scratch 0      # and seeds 1, 2
python train.py resnet18 0     # and seeds 1, 2
python predict.py testset
python evaluate.py
```

Inference demo on a new photo (needs `runs/resnet18_seed0/model.pt`, see weights link below):

```
python predict.py demo my_photo.jpg
```

## Results

TODO after training.

## Trained weights

TODO link.
