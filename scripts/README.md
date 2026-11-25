# Data Lead Utilities

## Current provisional dataset workflow

Use the three hardened repository scripts:

| Script | Purpose |
|---|---|
| setup_provisional_dataset.py | Verify frozen membership and generate portable runtime configurations |
| validate_exported_dataset.py | Verify dataset structure, annotations, checksums and split integrity |
| prepare_provisional_ablations.py | Reproduce frozen training subsets and statistics |

Requirements: Python 3.10 or newer, PyYAML and Pillow.

Install dependencies in your environment:

    python3 -m pip install PyYAML Pillow

Use an authorized extraction of the provisional v1,
revision 2 archive.

From the repository root, set DATASET to the extracted
directory containing split_manifest.csv:

    DATASET="/path/to/extracted/dataset"

    python3 scripts/setup_provisional_dataset.py "$DATASET"

    python3 scripts/validate_exported_dataset.py "$DATASET"

    python3 scripts/prepare_provisional_ablations.py "$DATASET"

    python3 scripts/setup_provisional_dataset.py "$DATASET"

    python3 scripts/validate_exported_dataset.py "$DATASET"

The default trusted integrity reference is:

    results/dataset_v1/dataset_integrity.json

An alternative trusted reference can be supplied using
the --integrity argument.

The ablation utility reproduces portable relative
training lists. Run setup again afterward to regenerate
machine-specific runtime paths.

Do not regenerate the trusted reference from an
unverified or modified dataset.

## Training configurations

After successful setup:

- data_25.yaml: 194 training images.
- data_50.yaml: 388 training images.
- data_100.yaml: 775 training images.
- data.yaml: complete training partition.

Validation and test membership remain fixed.

Use validation for model selection.
Reserve testing for final evaluation.

## Archive compatibility

The unchanged revision 2 archive includes its original
setup_dataset.py utility.

The hardened repository scripts were developed and
verified afterward. Prefer the repository utilities for
trusted integrity validation and reproducibility.

The archive has not been repackaged.

## Historical utilities

These scripts belong to the earlier campus workflow:

- build_final_dataset.py
- check_dataset.py
- generate_dataset_statistics.py
- make_contact_sheets.py
- plan_location_split.py
- prepare_data_ablations.py

They are retained for historical reference.

Their earlier synthetic tests do not establish
compatibility with the current provisional dataset.

Do not mix their directory conventions with the current
dataset workflow.

## Scope

The current scripts validate and prepare data.
They do not train or evaluate a detector.

Technical validation does not establish source rights,
geographic separation or final release approval.

The ablation utility uses temporary dataset copies.
Allow sufficient disk space for these operations.

Output publication is not transactional against
unexpected disk or operating-system failures.
