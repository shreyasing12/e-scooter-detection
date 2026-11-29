# CS4391 E-Scooter Detection - Data Lead

Data Lead: Roshini

Dataset: provisional v1, package revision 2.

## Current status

The current dataset contains 1107 curated external-source
images and 1107 matching YOLO annotation files.

The Data Lead performed external dataset auditing,
manual annotation verification, orientation classification,
bounding-box corrections where necessary, curation,
partitioning, training subset preparation, statistics,
technical validation and portable packaging.

Original image attribution remains with the respective
dataset creators.

## Dataset statistics

| Partition | Images | Upright boxes | Fallen boxes |
|---|---:|---:|---:|
| Train | 775 | 797 | 28 |
| Validation | 166 | 168 | 6 |
| Test | 166 | 178 | 6 |
| Total | 1107 | 1143 | 40 |

Class mapping:

- 0: scooter_upright
- 1: scooter_fallen

Nested training subsets contain 194, 388 and 775 images.
Validation and test partitions remain fixed.

## Current documentation

- [Dataset handoff](docs/dataset_v1_handoff.md)
- [Verification update](docs/dataset_v1_verification_update.md)
- [Remaining tasks](docs/data_lead_remaining_tasks.md)
- [Labeling guide](docs/labeling_guide.md)
- [Report sections](docs/report/data_lead_sections_v1.md)
- [Presentation content](docs/presentation/data_lead_slides_v1.md)
- [Dataset figures](docs/figures/dataset_v1/README.md)
- [Script instructions](scripts/README.md)

## Reproducibility records

- [Package information](results/dataset_v1/package_info.json)
- [Trusted integrity reference](results/dataset_v1/dataset_integrity.json)
- [Technical audit](results/dataset_v1/technical_audit.json)
- [Dataset statistics](results/dataset_v1/dataset_statistics.csv)
- [Ablation statistics](results/dataset_v1/ablation_statistics.csv)
- [Source distribution](results/dataset_v1/source_distribution.csv)
- [Source verification](results/dataset_v1/source_verification.json)
- [Data preparation record](results/dataset_v1/data_preparation_record.json)
- [YOLO compatibility](results/dataset_v1/yolo_compatibility.json)

## Technical verification

The three hardened repository scripts passed individual
and integrated regression tests under normal and
optimized Python execution.

All 2214 image and annotation files and four frozen
manifests were verified against trusted SHA256 references.

Exact subset membership and statistics were reproduced.

Corrupted annotations, modified images, altered manifests
and stale validation reports were rejected in applicable
regression tests.

## Historical materials

The original campus-collection instructions, handoff,
report draft, presentation draft and legacy scripts
are preserved for project history.

Use the current provisional dataset documentation
and utilities rather than the historical workflow.

## Release limitations

The dataset remains provisional.

Geographic separation, complete lighting metadata,
independent annotation cross-checking, privacy screening,
underlying image rights and course approval remain
unconfirmed or incomplete.

Fallen scooters are underrepresented and no verified
negative-only images are included.

Do not publish or redistribute the dataset until
outstanding permissions and course approval are resolved.

Technical validation is not model performance.
Actual ablation training and model evaluation remain pending.
