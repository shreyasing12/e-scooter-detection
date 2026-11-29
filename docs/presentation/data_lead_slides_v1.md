# E-Scooter Detection: Data Lead Presentation

Dataset: provisional v1
Package revision: 2
Data Lead: Roshini

## Slide 1 - Problem and Motivation

### On-slide content

- Fallen e-scooters can obstruct pedestrian pathways.
- Detect electric scooters in images and video.
- Distinguish upright and fallen orientations.
- Fine-tune a lightweight pretrained YOLO detector.

### Speaker notes

Electric scooters provide convenient transportation,
but fallen scooters may obstruct sidewalks, ramps
and pedestrian access.

Our project investigates whether an object detector
can identify electric scooters and distinguish their
orientation while maintaining practical inference speed.

The two target classes are upright and fallen scooters.

The current dataset supports this detection task,
while campus-specific generalization remains to be
established through evaluation.

### Suggested visual

A simple two-class detection illustration.
Use approved dataset examples only after source and
privacy requirements are satisfied.

## Slide 2 - Dataset Acquisition and Curation

### On-slide content

- 1107 curated external images.
- Two original Roboflow dataset sources.
- 1189 recorded candidate-image review decisions.
- 1183 verified-format object annotations.

### Dataset source distribution

| Original source | Images |
|---|---:|
| scooter v1 | 931 |
| Scooters v1 | 176 |
| Total | 1107 |

### Curation outcomes

| Review outcome | Images |
|---|---:|
| Initially approved | 1109 |
| Rejected | 15 |
| Deferred | 65 |
| Subsequently withheld | 2 |
| Final provisional dataset | 1107 |

### Speaker notes

The original proposal targeted independently collected
campus photographs. During project execution, the team
adopted an external-image acquisition workflow.

As Data Lead, I audited the imported datasets and
performed manual curation and annotation review.

The first source originally contained generic object
annotations, which I reviewed and converted into
our project-specific orientation classes.

Two initially approved images were withheld because
their object identity or orientation remained ambiguous.

The resulting provisional dataset contains 1107 images.

Course approval and underlying source usage rights
remain unconfirmed.

### Suggested visual

Curation workflow diagram and source distribution chart.

## Slide 3 - Annotation Methodology

### On-slide content

- Class 0: scooter_upright.
- Class 1: scooter_fallen.
- One tight bounding box per identifiable scooter.
- Manual class verification and box corrections.
- Exclude unresolved or non-target examples.

### Speaker notes

Upright scooters include scooters standing on their
wheels, supported by a kickstand, leaning upright
against a support or being ridden.

Fallen scooters are lying on their side or tipped
over with the body or handlebar resting on the ground.

I reviewed existing annotations, corrected orientation
classes and adjusted bounding boxes where necessary.

Images containing multiple identifiable scooters
receive separate boxes for each scooter.

Annotations use normalized YOLO bounding-box coordinates.

The manual review is separate from the planned
independent 10 percent annotation cross-check,
which remains pending.

### Suggested visual

One verified upright annotation and one verified
fallen annotation, subject to image usage and
privacy approval.

## Slide 4 - Dataset Splitting and Statistics

### On-slide content

- Approximately 70/15/15 partitioning.
- Known related-image groups kept together.
- Both classes represented in every partition.
- Fixed validation and test partitions.

### Dataset statistics

| Partition | Images | Upright | Fallen |
|---|---:|---:|---:|
| Training | 775 | 797 | 28 |
| Validation | 166 | 168 | 6 |
| Testing | 166 | 178 | 6 |
| Total | 1107 | 1143 | 40 |

### Speaker notes

The dataset contains 775 training images,
166 validation images and 166 test images.

The partitioning process considered known related
images, original source partitions and minority-class
representation.

No exact image hash or known related-image group
was detected across partitions.

Geographic identifiers were unavailable, so this
is not a verified geographic location-based split.

The dataset contains 1143 upright annotations
and 40 fallen annotations.

Fallen scooters represent approximately 3.38 percent
of all annotations, which is an important limitation.

### Suggested visual

Dataset partition chart and class distribution chart.

## Slide 5 - Data-Fraction Ablation

### On-slide content

- Compare 25%, 50% and 100% of training data.
- Nested, reproducible training subsets.
- Same validation and test partitions.
- Hold model and training settings constant.

### Training subset statistics

| Fraction | Images | Upright | Fallen |
|---|---:|---:|---:|
| 25% | 194 | 200 | 7 |
| 50% | 388 | 395 | 14 |
| 100% | 775 | 797 | 28 |

### Speaker notes

The data-fraction experiment is intended to evaluate
how training-data quantity affects detection performance.

I prepared three nested subsets containing 194,
388 and 775 training images using random seed 42.

Every subset contains both scooter classes.

The same 166 validation images and 166 test images
are retained across all three configurations.

Model architecture, pretrained initialization,
image size, optimizer, augmentation, epochs and
training seed should remain consistent.

The subsets are technically verified, but the actual
training runs and performance comparison remain pending.

### Suggested visual

Training subset size chart.

Add measured validation performance only after
the experiments have been completed and verified.

## Slide 6 - Quality Control and Limitations

### On-slide content

- 1107 image-label pairs validated.
- Zero technical validation errors.
- Zero detected exact hash or known group leakage.
- YOLO dataset loading and reproducibility passed.

### Limitations

- Fallen annotations: 3.38 percent.
- Geographic separation unverified.
- No verified negative-only images.
- Independent annotation cross-check pending.

### Speaker notes

The dataset passed image readability, annotation
geometry, class mapping, manifest consistency and
known leakage checks.

Ultralytics dataset loading was verified for all
three training subsets and both evaluation partitions.

The repository preparation scripts reproduced
the same training subset manifests and statistics.

All 2214 image and label files remained byte-identical.

These checks establish technical consistency,
not semantic annotation accuracy or model performance.

The small fallen class, incomplete geographic and
lighting metadata, and lack of verified negative-only
images must be considered when interpreting results.

Independent annotation cross-checking, privacy
verification, source permissions and course approval
remain outstanding.

### Suggested visual

Technical verification summary and limitation table.

## Data Lead Contribution Statement

Roshini performed external dataset auditing, manual
curation, annotation verification, orientation
classification, bounding-box corrections where
necessary, duplicate screening, dataset partitioning,
nested training subset preparation, statistics,
technical validation and reproducible packaging.

These contributions do not imply ownership or original
capture of the externally sourced photographs.

## Original Dataset References

1. capstone1. scooter, version 1. Roboflow Universe.
   https://universe.roboflow.com/1-rtt72/scooter-etuqi/dataset/1

2. Dataset. Scooters, version 1. Roboflow Universe.
   https://universe.roboflow.com/dataset-elrwz/scooters-5yqtk/dataset/1

## Integration Notes

This document supersedes the earlier campus-collection
presentation draft for the current provisional dataset.

The final team presentation must incorporate verified
model results, experimental settings and failure
analysis when those become available.

No model performance values are claimed here.
