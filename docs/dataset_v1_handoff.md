# E-Scooter Detection Dataset

Dataset version: provisional v1
Package revision: 2
Release status: PROVISIONAL

## Dataset Overview

- Total images: 1107
- Total annotations: 1183
- Training images: 775
- Validation images: 166
- Test images: 166
- Upright annotations: 1143
- Fallen annotations: 40

## Class Mapping

- 0: scooter_upright
- 1: scooter_fallen

## Data Preparation and Contributions

Data Lead: Roshini

The Data Lead completed the following work:

- External dataset inspection and technical auditing.
- Manual curation and annotation review.
- Verification of upright and fallen scooter orientations.
- Conversion of generic scooter annotations into
  project-specific orientation classes.
- Bounding-box corrections where necessary.
- Exclusion of ambiguous or unsuitable images.
- Exact duplicate and potential related-image screening.
- Class-aware dataset partitioning.
- Preparation of nested training subsets.
- Dataset statistics and technical validation.
- YOLO compatibility testing and portable packaging.

A total of 1189 candidate images received review decisions.

- Approved: 1109
- Rejected: 15
- Deferred: 65

Two approved images were subsequently withheld
because of unresolved object or orientation ambiguity.

The resulting dataset contains 1107 images.

## Original Dataset Sources

### Source 1: scooter, version 1

Publisher: capstone1

Source:
https://universe.roboflow.com/1-rtt72/scooter-etuqi/dataset/1

Selected images: 931

The original export used a generic object class.

The Data Lead manually verified the selected annotations,
assigned upright and fallen scooter classes, and corrected
bounding boxes where necessary.

The source export declares a CC BY 4.0 license.

### Source 2: Scooters, version 1

Publisher: Dataset

Source:
https://universe.roboflow.com/dataset-elrwz/scooters-5yqtk/dataset/1

Selected images: 176

Existing orientation annotations were reviewed during
curation and dataset preparation.

The contributor reported auto-orientation,
640 x 640 resizing and no additional augmentation.

Publisher-level license and augmentation information
require independently supported verification.

Original image attribution remains with the respective
dataset creators. Project-specific annotation review,
classification and dataset preparation were performed
by the Data Lead.

Underlying image rights and course permission
remain unconfirmed.

## Setup

After extracting the archive, install PyYAML
and run the following from the dataset directory:

    python3 setup_dataset.py

Setup is required before using the YOLO configurations.

It regenerates machine-specific paths for the current
computer or Google Colab environment.

## Training Subsets

- data_25.yaml: 194 training images
- data_50.yaml: 388 training images
- data_100.yaml: 775 training images

All subsets are nested and use random seed 42.

Validation and test partitions remain fixed.

Use consistent architecture, initialization, epochs,
image size, optimizer, augmentation and training seed.

Use validation for model selection.
Reserve testing for final evaluation.

## Technical Verification

- Image readability and label integrity: PASS
- Exact cross-split hash screening: PASS
- Known related-group separation: PASS
- Ultralytics dataset loading: PASS
- Repository script reproducibility: PASS
- Exact training subset reproduction: PASS

Runtime compatibility was tested with Ultralytics
8.4.215 and PyTorch 2.2.2 on CPU at image size 640.

No model training or performance results are claimed.

## Limitations

- Fallen annotations represent 3.38 percent of all boxes.
- Validation contains four fallen-positive images.
- Testing contains six fallen-positive images.
- No verified negative-only images are included.
- Geographic separation is unverified.
- Lighting metadata are incomplete.
- Independent annotation cross-checking is pending.
- Privacy screening has not been independently established.
- Duplicate screening cannot exclude all related scenes.
- Source permissions and course approval remain pending.

Do not publish or redistribute until outstanding
source permissions and course approval are resolved.

Package revision 2 preserves the original dataset,
annotations, split assignments and training subsets.

## Package Identification

- Dataset version: provisional v1
- Package revision: 2
- Archive: CS4391_E_Scooter_Dataset_Provisional_v1_Rev2.zip
- Archive size: 62823958 bytes
- Archive entries: 2237

SHA256:

    5170b8f2002d7e5f76517524f8cc0b8acff348808b62f8b79e27e46d72d588c3

The original package is preserved separately.

## Repository Utilities

The repository provides:

- scripts/setup_provisional_dataset.py
- scripts/validate_exported_dataset.py
- scripts/prepare_provisional_ablations.py

Run these utilities with the extracted dataset
directory as the positional argument.

The packaged setup_dataset.py script can also
be executed directly from the dataset directory.

The original campus collection documents describe
the earlier planned workflow. This handoff describes
the external-image dataset currently prepared.

Internal source identifiers are retained for
reproducibility and provenance tracking.

Technical preparation is complete for the
current provisional dataset. Final release
approval remains pending.

## Hardened Repository Workflow

The current repository utilities include trusted
SHA256 integrity verification and mandatory validation
checks that remain active under optimized Python.

Use the workflow documented in
[scripts/README.md](../scripts/README.md).

The repository scripts were hardened after revision 2
was packaged. The archive remains unchanged and contains
the earlier packaged setup utility.

Prefer the hardened repository utilities when
performing reproducibility and integrity checks.

All three repository utilities passed integrated
regression testing on November 25, 2026.

See [technical audit](../results/dataset_v1/technical_audit.json)
for the recorded verification results.
