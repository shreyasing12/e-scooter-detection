# Dataset v1 Verification Update

Dataset version: provisional v1
Package revision: 2
Release status: PROVISIONAL

## Technical Validation

- Images: 1107
- Label files: 1107
- Upright annotations: 1143
- Fallen annotations: 40
- Validation errors: 0
- Detected cross-split exact hash leaks: 0
- Detected cross-split known group leaks: 0

## Runtime Compatibility

Ultralytics 8.4.215 and PyTorch 2.2.2 were
tested on CPU with image size 640.

All three training subsets and both evaluation
partitions passed dataset loading checks.

No model weights were required.
No model training was performed.

## Reproducibility

The repository setup, validation and ablation
scripts passed execution tests on a temporary
dataset extraction.

All training subset manifests and statistics
were reproduced exactly.

All 2214 image and label files remained
byte-identical.

## Training Subset Source Distribution

| Fraction | scooter v1 | Scooters v1 | Total |
|---|---:|---:|---:|
| 25% | 171 | 23 | 194 |
| 50% | 344 | 44 | 388 |
| 100% | 682 | 93 | 775 |

Source proportions were not explicitly stratified.

## Source Verification

Source 1: scooter v1, publisher capstone1.

The source export declares CC BY 4.0.

Source 2: Scooters v1, publisher Dataset.

The contributor reported auto-orientation,
640 x 640 resizing and no additional augmentation.

Publisher-level license and augmentation
information for Source 2 remain independently
unconfirmed.

Underlying image rights and course permission
remain unconfirmed for the external-image workflow.

## Data Lead Contributions

Roshini performed dataset auditing, manual
annotation review, orientation classification,
bounding-box corrections where necessary,
curation, partitioning, training subset
preparation, statistics and technical validation.

Original image attribution remains with the
respective dataset creators.

## Package Revision 2

The revised package removes embedded personal
machine paths from the distributed configurations
and training lists.

Setup is required after extraction.

All images, labels and four manifests remain
identical to the original package.

## Remaining Limitations

- Geographic separation is unverified.
- Lighting metadata are incomplete.
- Fallen scooters are underrepresented.
- No verified negative-only images are included.
- Independent annotation cross-checking is pending.
- Privacy screening has not been independently established.
- Underlying image rights and course permission are pending.
- Actual model training and evaluation remain pending.

Technical validation is not final release approval.

## Hardened Script Regression - November 25, 2026

The repository validator, portable setup utility and
ablation preparation utility passed individual and
integrated regression tests.

Verified outcomes include:

- Mandatory validation under normal and optimized Python.
- Trusted image, annotation and manifest integrity.
- Rejection of corrupted annotations and modified images.
- Rejection of altered frozen subset manifests.
- Fresh validation rather than reliance on stale PASS reports.
- Exact nested training subset reproduction.
- Fixed validation and test membership.
- Preservation of generated outputs during tested failures.
- Successful restoration and exact output reproduction.
- Preservation of all 2214 image and annotation files.
- Preservation of all four frozen manifests.

Repository statistics match archived statistics.
CSV line-ending differences were verified to contain
identical rows and values.

The revised archive and unrelated repository files
remained unchanged throughout integrated testing.

The archive's packaged setup utility predates the
hardened repository implementation.

These tests establish technical reproducibility,
not semantic annotation perfection, model performance
or final dataset release approval.
