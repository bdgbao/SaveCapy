# Capybara detection dataset summary

**Verified November 28, 2026.** The primary dataset in `data/capybara/` is prepared for training and in-dataset evaluation with YOLOv8 and RT-DETR-L. The downloaded dataset in `data/hydrochoerus_hydrochaeris/` is reserved for external evaluation.

## Original primary dataset

The FCU Capybara v1 Roboflow export contained **4,525 JPEGs and 8,920 YOLO bounding boxes**. The export notes document auto-orientation, stretching to 256 × 256 pixels, and exposure augmentation. The export is licensed CC BY 4.0. [Roboflow dataset](https://universe.roboflow.com/fcu-4rtty/capybara-laaqx/dataset/1) · [Local export notes](capybara/README.roboflow.txt) · [Original ZIP](capybara.v1i.yolov8.zip)

| Original split | Images | `capybara` boxes (ID 1) | `15` boxes (ID 0) | Total boxes | Empty label files |
|---|---:|---:|---:|---:|---:|
| Train | 3,950 | 6,907 | 881 | 7,788 | 3 |
| Validation | 421 | 708 | 131 | 839 | 1 |
| Test | 154 | 269 | 24 | 293 | 0 |
| **Total** | **4,525** | **7,884** | **1,036** | **8,920** | **4** |

Every image decoded and had a matching label file. The audit found 145 byte-identical duplicate pairs within the original training split. A separate screen flagged 132 validation images and 40 test images with training counterparts based on filename, box geometry, and image similarity. Visual checks confirmed grayscale variants across splits and nearly identical camera-trap frames with different filenames.

## Data preparation

1. **Merged the classes.** A visual review of 30 images labeled `15` found that the boxed animals appeared to be capybaras. We merged `15` and `capybara` into one class, `capybara` (ID 0). The initial merge preserved all 8,920 boxes and their coordinates. Standard YOLO labels still carry the leading `0` on each box row. [Original annotation examples](class-15-samples.png)
2. **Rebuilt the splits by image group.** The grouping used filename stems, exact image hashes, and visual similarity to keep versions of the same image and closely related camera-trap frames together. The first rebuild used one representative per detected variant group and placed 3,226 extra pairs in an archive folder.
3. **Restored distinct variants.** We returned 3,081 image–label pairs to their assigned splits and kept one active image per SHA-256 hash. The remaining 145 byte-identical copies and their labels are preserved outside the active splits.

## Processed dataset

| Split | Images | Share | Capybara boxes | Empty label files |
|---|---:|---:|---:|---:|
| Train | 3,091 | 70.6% | 6,091 | 0 |
| Validation | 648 | 14.8% | 1,312 | 0 |
| Test | 641 | 14.6% | 1,246 | 3 |
| **Total** | **4,380** | **100%** | **8,649** | **3** |

- The [dataset configuration](capybara/data.yaml) points to `data/capybara/train/images`, `data/capybara/valid/images`, and `data/capybara/test/images`. Each split has a matching `labels/` directory.
- The [split manifest](capybara/split_manifest.json) records the original split, assigned split, and current path for each pair. Paths in the manifest are relative to `data/capybara/`. Search the `files` array by filename. `retained: true` marks an active file. For an excluded copy, `duplicateOf` identifies the active image.
- The [excluded copies folder](capybara/excluded_variants/) contains 145 exact duplicate image–label pairs. Its subfolder names refer to the original export splits.

The final inventory has one label per active image, 4,380 unique active image hashes, and zero detected groups shared across splits. Source and sequence IDs were unavailable, so visually dissimilar frames from the same recording may still be grouped separately.

## Original and current external dataset

The `data/hydrochoerus_hydrochaeris/` folder is the original Roboflow v1 export. Its images are in `train/images/` and matching annotations in `train/labels/`. It is licensed CC BY 4.0. The export notes document auto-orientation and zero augmentation. The audit was read-only. [Local export notes](hydrochoerus_hydrochaeris/README.roboflow.txt) · [Roboflow dataset](https://universe.roboflow.com/jardim-botnico-ufjf-rcgb8/hydrochoerus-hydrochaeris/dataset/1) · [Original ZIP](<Hydrochoerus hydrochaeris.v1i.yolov8.zip>)

| Metric | External dataset |
|---|---:|
| JPEGs / matching label files | 912 / 912 |
| Bounding boxes | 1,061 |
| Class | `capivara` (ID 0) |
| Images with one box | 797 |
| Images with multiple boxes | 115 |
| Maximum boxes per image | 4 |
| Empty label files | 0 |
| Most common resolution | 500 × 375 pixels (434 images) |
| Median box area | 19.9% of image area |

All external images decoded, and the audit found zero malformed rows, out-of-bounds boxes, duplicate annotation rows, or byte-identical images. The 29 images flagged with a close thumbnail match within the external dataset include repeated camera-trap scenes. These scenes can carry extra weight in the aggregate score.

The cross-dataset audit found zero byte-identical matches against the active primary dataset. The three strongest thumbnail matches showed different scenes on visual inspection. This screen can miss heavily cropped or edited copies.

The external set includes daylight photos and infrared camera-trap frames. Its median box covers **19.9%** of the image, versus **12.0%** in the primary training split. Boxes smaller than 1/64 of the image account for **2.5%** of external annotations and **7.9%** of primary training annotations. The external set measures detection on images with annotated capybaras. It has no empty scenes for measuring false alarms on capybara-free images.

