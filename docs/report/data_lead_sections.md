> **Historical document.** This file records the earlier campus-collection plan or draft. It is preserved for project history and does not describe the current provisional dataset.
>
> Current documentation: [data_lead_sections_v1.md](data_lead_sections_v1.md).

# Data Lead Report Sections
## Detecting Parked and Fallen E-Scooters on Campus

### 1. Introduction

Electric scooters provide convenient transportation around university campuses, but improperly parked or fallen scooters can obstruct sidewalks, ramps, and pedestrian pathways. Automatically identifying these scooters could support campus accessibility and help distinguish normally parked scooters from those requiring attention.

This project investigates a computer vision approach for detecting e-scooters and classifying their orientation in images and video. Rather than developing a new detection architecture, the team proposes fine-tuning a pretrained YOLO object detector for two classes: `scooter_upright` and `scooter_fallen`.

The project also evaluates detection accuracy and inference speed against baseline detectors. The proposed evaluation includes mean average precision, precision, recall, F1 score, and frames per second. The intended outcome is a practical detector suitable for a live demonstration.

### 2. Dataset

#### 2.1 Data Collection

The project plan targets approximately 1,000 photographs, with each of four team members contributing approximately 250 images. The intended collection covers different campus locations, distances, camera angles, lighting conditions, and backgrounds.

The collection protocol also includes challenging negative examples, such as bicycles, motorcycles, and strollers without scooters. These examples are intended to help evaluate false detections.

The working dataset inventory currently contains 1,534 imported image records. This inventory is not equivalent to the finalized training dataset. Images must undergo annotation verification, provenance review, and approval before inclusion.

[TO COMPLETE: Final number of eligible images, original campus images, external images, locations, and lighting categories.]

#### 2.2 Dataset Organization

The intended dataset uses a location-based split:

- Training: approximately 70%
- Validation: approximately 15%
- Testing: approximately 15%

Images from the same recorded scene or location must remain in a single split to reduce the risk of leakage from visually similar examples.

The dataset follows YOLO object detection conventions, with corresponding image and label directories and a `data.yaml` file defining the dataset paths and two class names.

The test set will be frozen before final model selection and evaluation. Validation data will be used for model selection.

[TO COMPLETE: Actual split counts and frozen test-set confirmation.]

#### 2.3 Dataset Statistics

The final report will include image counts for each split, per-class annotation counts, negative-image counts, and recorded lighting categories.

[TO COMPLETE: Insert statistics generated from the verified real dataset.]

### 3. Annotation and Quality Control

#### 3.1 Annotation Protocol

The project uses two object detection classes:

- Class 0: `scooter_upright`
- Class 1: `scooter_fallen`

Annotators draw a tight bounding box around each visible scooter. Images containing multiple scooters require a separate box for each scooter. Bicycles, motorcycles, and strollers are not annotated as scooters.

Ambiguous cases, including leaning, partially occluded, and ridden scooters, must be handled consistently using the team's labeling guide.

Each team member is responsible for annotating their own collected photographs using the shared labeling project.

#### 3.2 Annotation Verification

The project plan specifies an independent cross-check of approximately 10% of labeled images. A second team member should review selected images without seeing the original annotations. Differences in class selection or bounding-box placement must be resolved, and the labeling guide updated where needed.

A provisional review-selection file has been prepared, but independent review and agreement measurement remain pending.

#### 3.3 Dataset Validation

The data preparation workflow includes checks for valid YOLO labels, class identifiers, bounding-box coordinates, duplicate images, and location leakage between splits.

The dataset builder, statistics generator, and data-fraction subset preparation have passed synthetic end-to-end tests. These tests demonstrate pipeline functionality but do not establish the quality of the real dataset.

[TO COMPLETE: Report real annotation verification outcomes, any exclusions, and final validation results.]

### 4. Data-Fraction Ablation Methodology

To investigate the effect of training-set size, the project plans experiments using 25%, 50%, and 100% of the training images.

The subsets are prepared while keeping scene groups together. Each experiment should use the same model configuration and training settings supplied by the YOLO training lead, changing only the amount of training data.

Performance will be compared using the team's shared evaluation metrics.

[TO COMPLETE: Training configuration, actual subset sizes, run identifiers, validation metrics, and interpretation.]

### Data Lead Reporting Notes

This document is a draft. No final real-dataset statistics, annotation agreement rates, or model performance numbers have been claimed.
