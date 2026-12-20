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
* Kaggle dataset with the exact images used: https://www.kaggle.com/datasets/alibekramazanov/car-brands-web
* Up to 300 images per brand were downloaded (1500 in total). For Toyota, the same number of images
  was taken from every model (50 x 6 models), because in the first download the huge
  "Toyota Land Cruiser" category (mostly old and military vehicles) dominated; the other four brands
  were sampled at random from all their models together (earlier version of `scrape_commons.py`).
* **Manual cleaning** (same rule for every brand): removed photos that are not an outside view of
  the car body (interior, engine bay, close-ups of parts or badges, scale models and toys, drawings,
  brochures), plus military, rally and heavily modified vehicles. Older generations of a model were
  **kept**. 310 of 1500 images removed (2% for Changan, 22-26% for the other brands);
  `train.py` skips files listed in `metadata.csv` that were deleted. Result: **936 train / 254 val**.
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

Trained on Kaggle (Tesla T4), notebook `kaggle_run.ipynb`. Locally (Python 3.11):

```
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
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

Main metric: macro-F1 (mean of per-class F1, every brand counts equally). 3 seeds per model,
mean ± std. Validation = web photos (in-distribution), test = my phone photos.

| model | val macro-F1 | phone macro-F1 |
|---|---|---|
| small CNN from scratch | 0.295 ± 0.026 | 0.175 ± 0.021 |
| ResNet-18, ImageNet-pretrained, fine-tuned | 0.689 ± 0.035 | 0.393 ± 0.032 |

* **Main comparison** (paired bootstrap over the same phone photos, whole cars resampled, 2000 iterations,
  macro-F1 averaged over 3 seeds): ResNet-18 − scratch = **+0.218, 95% CI [+0.156, +0.278]**.
* **Domain drop** of ResNet-18 (val − phone, val groups and phone cars resampled independently):
  **0.296, 95% CI [0.221, 0.372]**.
* **Calibration** (ResNet-18, mean of 3 seeds; temperature fitted on validation only, T ≈ 1.86–2.10):
  ECE (expected calibration error) on val 0.153 → 0.065, on phone photos 0.330 → 0.165.
* **Selective prediction** (seed 0): threshold 0.904 chosen on validation so that accuracy on accepted
  web photos ≥ 0.95. On phone photos it accepts only **9%** of photos, with accuracy 0.90 on them
  (0.40 without abstaining).
* **Phone accuracy by condition** (ResNet-18, mean of 3 seeds): badge visible 0.45 vs not visible 0.27;
  front 0.52, front34 0.50, rear34 0.33, rear 0.32, side 0.26; indoor 0.46, day 0.41, night 0.37.

### Hypotheses

1. ResNet-18 beats the scratch CNN on phone photos: **supported** (CI above 0).
2. Domain drop > 0: **supported**, and large (≈0.3 macro-F1).
3. Badge not visible is harder: **supported** (0.27 vs 0.45 accuracy).
4. Temperature scaling helps less on phone photos: **not supported as written** (negative result).
   In absolute terms ECE fell more on phone photos (−0.165) than on validation (−0.088), but after
   scaling the phone ECE is still 2.5× the validation ECE: one global temperature fixes general
   over-confidence, not confident mistakes caused by the shift.

### Failure analysis

135 of 225 phone photos are wrong (ResNet-18, seed 0). 29 of them were labelled by cause by hand
(`results/errors.csv`, `results/failure_gallery_by_cause.jpg`, made by `gallery.py`):

| cause | errors | meaning |
|---|---|---|
| look-alike | 11 | brands of one group or similar design: Hyundai↔Kia, Toyota↔Lexus |
| angle | 7 | side or rear view, only part of the car |
| background | 6 | many other cars or a busy background |
| generation | 3 | good photo, but this generation is rare in the web data (2018+ Camry → Changan) |
| light | 2 | dark, glare |

The model over-predicts `lexus` (11 of 29 labelled errors).

## Trained weights

https://www.kaggle.com/datasets/alibekramazanov/car-brands-weights — unzip into the repository root
(it creates `runs/<model>_seed<k>/model.pt`).

## AI use

Code, README and report drafts were written with the help of Claude (Anthropic). I collected and
labelled the test set myself, ran all experiments, checked every number against the saved predictions
and can explain every line.
