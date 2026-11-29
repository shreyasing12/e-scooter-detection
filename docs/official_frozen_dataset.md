# Official Frozen Experimental Dataset

## Data Lead Approval

- Approved by: Roshini Lidwin, Data Lead
- Approval date: November 29, 2026
- Course: CS 4391 - Foundations of Computer Vision
- Dataset designation: Provisional v1 Rev2
- Dataset version: provisional_v1
- Package revision: 2
- Team experimental status: Official frozen dataset
- Distribution release status: Provisional

I confirm that Provisional v1 Rev2 is the frozen dataset
revision prepared, curated and technically validated by
the Data Lead and used in the 25%, 50% and 100%
data-fraction training experiments.

I approve this revision as the official frozen experimental
dataset for the team's project, subject to the documented
limitations and applicable course and source permissions.

## Reference Archive

Filename: `CS4391_E_Scooter_Dataset_Provisional_v1_Rev2.zip`

SHA-256:

`5170b8f2002d7e5f76517524f8cc0b8acff348808b62f8b79e27e46d72d588c3`

Archive size: 62823958 bytes

The original archive, images, annotations, class mapping,
partition membership and training subset manifests remain
unchanged.

## Dataset Statistics

| Partition | Images | Upright boxes | Fallen boxes |
|---|---:|---:|---:|
| Training | 775 | 797 | 28 |
| Validation | 166 | 168 | 6 |
| Reserved test | 166 | 178 | 6 |
| Total | 1107 | 1143 | 40 |

Total bounding boxes: 1183.

Class mapping:

- 0: scooter_upright
- 1: scooter_fallen

Nested training subsets:

- 25%: 194 images
- 50%: 388 images
- 100%: 775 images

## Technical Verification

- Technical validation: PASS
- Runtime validation: PASS
- Reproducibility validation: PASS
- Recorded validation errors: 0
- Detected cross-split exact hash leaks: 0
- Detected cross-split known group leaks: 0

The recorded technical audit verified all 1107 images,
1107 annotation files and four frozen manifests.

## Evaluation Protocol

Model selection and hyperparameter decisions must use
the validation partition.

The reserved 166-image test partition is designated for
held-out evaluation and must not be used for model
selection, training or hyperparameter tuning.

All reported experiments should retain the designation
Provisional v1 Rev2 and identify the evaluation partition.

This approval confirms the Data Lead's technical acceptance
of the dataset. It does not independently certify another
team member's training archive or evaluation procedure.

## Remaining Limitations

- Independent annotation cross-checking remains unconfirmed.
- Geographic separation remains unverified.
- Lighting classification remains unverified.
- Fallen scooters are underrepresented.
- No verified negative-only images are included.
- Independent privacy screening remains unconfirmed.
- Source permissions and underlying image rights remain
  unconfirmed.
- Formal course authorization remains unconfirmed.
- Public redistribution is not approved.
- The additional 214-image collection is not part of Rev2.

This designation does not constitute instructor approval,
source licensing approval or unrestricted release approval.

## Supporting Records

- [Dataset handoff](dataset_v1_handoff.md)
- [Verification update](dataset_v1_verification_update.md)
- [Package information](../results/dataset_v1/package_info.json)
- [Dataset statistics](../results/dataset_v1/dataset_statistics.json)
- [Validation report](../results/dataset_v1/validation_report.json)
- [Technical audit](../results/dataset_v1/technical_audit.json)
- [Integrity reference](../results/dataset_v1/dataset_integrity.json)
- [Source verification](../results/dataset_v1/source_verification.json)

This document records the official team dataset designation
without modifying historical validation records, dataset
contents or experimental results.
