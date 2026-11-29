"""Reproduce and verify the frozen training-data ablations."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


ALGORITHM = 'import csv\nimport json\nimport random\nimport argparse\nfrom pathlib import Path\nfrom collections import defaultdict, Counter\nparser = argparse.ArgumentParser()\nparser.add_argument(\'dataset\', nargs=\'?\', default=\'data/provisional_dataset_v1\')\nargs = parser.parse_args()\nroot = Path(args.dataset).resolve()\nvalidation = json.loads((root / \'validation_report.json\').read_text())\nif not validation[\'technical_validation\'] == \'PASS\':\n    raise ValueError("Validation failed: validation[\'technical_validation\'] == \'PASS\'")\nwith (root / \'split_manifest.csv\').open() as f:\n    rows = list(csv.DictReader(f))\ntrain = [r for r in rows if r[\'split\'] == \'train\']\nvalid = [r for r in rows if r[\'split\'] == \'valid\']\ntest = [r for r in rows if r[\'split\'] == \'test\']\nif not len(train) == 775:\n    raise ValueError(\'Validation failed: len(train) == 775\')\nif not len(valid) == 166:\n    raise ValueError(\'Validation failed: len(valid) == 166\')\nif not len(test) == 166:\n    raise ValueError(\'Validation failed: len(test) == 166\')\ngroups = defaultdict(list)\nfor row in train:\n    groups[row[\'potential_leakage_group\']].append(row)\nfallen_groups = []\nupright_groups = []\nfor group, members in sorted(groups.items()):\n    if any((int(r[\'fallen_boxes\']) > 0 for r in members)):\n        fallen_groups.append(group)\n    else:\n        upright_groups.append(group)\nrng = random.Random(42)\nrng.shuffle(fallen_groups)\nrng.shuffle(upright_groups)\nselected = set()\nselected_images = 0\nselected_fallen = 0\ntotal_fallen = sum((int(r[\'fallen_boxes\']) for r in train))\ntargets = {25: 194, 50: 388, 100: 775}\noutput = root / \'ablations\'\noutput.mkdir(exist_ok=True)\n\ndef add_group(group):\n    global selected_images, selected_fallen\n    if group in selected:\n        return\n    selected.add(group)\n    selected_images += len(groups[group])\n    selected_fallen += sum((int(r[\'fallen_boxes\']) for r in groups[group]))\nsummaries = []\nsubset_ids = {}\nprint(\'===== BATCH 24: TRAINING ABLATIONS =====\')\nfor percentage, target in targets.items():\n    fallen_target = round(total_fallen * percentage / 100)\n    if percentage == 100:\n        for group in groups:\n            add_group(group)\n    else:\n        for group in fallen_groups:\n            if selected_fallen >= fallen_target:\n                break\n            if group in selected:\n                continue\n            if selected_images + len(groups[group]) <= target:\n                add_group(group)\n        for group in upright_groups:\n            if selected_images >= target:\n                break\n            if group in selected:\n                continue\n            if selected_images + len(groups[group]) <= target:\n                add_group(group)\n        if selected_images < target:\n            for group in groups:\n                if selected_images >= target:\n                    break\n                if group in selected:\n                    continue\n                if selected_images + len(groups[group]) <= target:\n                    add_group(group)\n    subset = sorted([r for r in train if r[\'potential_leakage_group\'] in selected], key=lambda r: r[\'image_id\'])\n    if not len(subset) == target:\n        raise ValueError((percentage, len(subset), target))\n    ids = {r[\'image_id\'] for r in subset}\n    subset_ids[percentage] = ids\n    upright = sum((int(r[\'upright_boxes\']) for r in subset))\n    fallen = sum((int(r[\'fallen_boxes\']) for r in subset))\n    if not upright > 0:\n        raise ValueError(\'Validation failed: upright > 0\')\n    if not fallen > 0:\n        raise ValueError(\'Validation failed: fallen > 0\')\n    for row in subset:\n        if not row[\'split\'] == \'train\':\n            raise ValueError("Validation failed: row[\'split\'] == \'train\'")\n        if not (root / row[\'dataset_image\']).is_file():\n            raise ValueError("Validation failed: (root / row[\'dataset_image\']).is_file()")\n        if not (root / row[\'dataset_label\']).is_file():\n            raise ValueError("Validation failed: (root / row[\'dataset_label\']).is_file()")\n    list_file = output / f\'train_{percentage}.txt\'\n    list_file.write_text(\'\'.join((\'../\' + r[\'dataset_image\'] + \'\\n\' for r in subset)))\n    with (output / f\'train_{percentage}_manifest.csv\').open(\'w\', newline=\'\') as f:\n        writer = csv.DictWriter(f, fieldnames=list(subset[0]))\n        writer.writeheader()\n        writer.writerows(subset)\n    summary = {\'experiment_percentage\': percentage, \'training_images\': len(subset), \'actual_training_percentage\': round(100 * len(subset) / len(train), 2), \'upright_boxes\': upright, \'fallen_boxes\': fallen, \'fallen_images\': sum((int(r[\'fallen_boxes\']) > 0 for r in subset)), \'validation_images\': len(valid), \'test_images\': len(test), \'training_groups\': len(selected), \'random_seed\': 42, \'release_status\': \'provisional\'}\n    summaries.append(summary)\n    print(f\'\\nEXPERIMENT: {percentage}%\')\n    for key, value in summary.items():\n        print(key, \':\', value)\nif not subset_ids[25] < subset_ids[50]:\n    raise ValueError(\'Validation failed: subset_ids[25] < subset_ids[50]\')\nif not subset_ids[50] < subset_ids[100]:\n    raise ValueError(\'Validation failed: subset_ids[50] < subset_ids[100]\')\nif not subset_ids[100] == {r[\'image_id\'] for r in train}:\n    raise ValueError("Validation failed: subset_ids[100] == {r[\'image_id\'] for r in train}")\nevaluation_ids = {r[\'image_id\'] for r in valid + test}\nevaluation_groups = {r[\'potential_leakage_group\'] for r in valid + test}\nfor percentage, ids in subset_ids.items():\n    if not not ids.intersection(evaluation_ids):\n        raise ValueError(\'Validation failed: not ids.intersection(evaluation_ids)\')\n    for group, members in groups.items():\n        member_ids = {r[\'image_id\'] for r in members}\n        overlap = ids.intersection(member_ids)\n        if not (not overlap or overlap == member_ids):\n            raise ValueError(\'Validation failed: not overlap or overlap == member_ids\')\n        if overlap:\n            if not group not in evaluation_groups:\n                raise ValueError(\'Validation failed: group not in evaluation_groups\')\nwith (output / \'ablation_statistics.csv\').open(\'w\', newline=\'\') as f:\n    writer = csv.DictWriter(f, fieldnames=list(summaries[0]))\n    writer.writeheader()\n    writer.writerows(summaries)\n(output / \'ablation_statistics.json\').write_text(json.dumps(summaries, indent=2))\nstatistics = []\nfor split in (\'train\', \'valid\', \'test\', \'all\'):\n    members = [r for r in rows if split == \'all\' or r[\'split\'] == split]\n    upright = sum((int(r[\'upright_boxes\']) for r in members))\n    fallen = sum((int(r[\'fallen_boxes\']) for r in members))\n    statistics.append({\'split\': split, \'images\': len(members), \'upright_boxes\': upright, \'fallen_boxes\': fallen, \'total_boxes\': upright + fallen, \'fallen_percentage\': round(100 * fallen / (upright + fallen), 2), \'fallen_images\': sum((int(r[\'fallen_boxes\']) > 0 for r in members)), \'negative_images\': sum((int(r[\'upright_boxes\']) == 0 and int(r[\'fallen_boxes\']) == 0 for r in members)), \'location_verified\': False, \'release_status\': \'provisional\'})\nwith (root / \'dataset_statistics.csv\').open(\'w\', newline=\'\') as f:\n    writer = csv.DictWriter(f, fieldnames=list(statistics[0]))\n    writer.writeheader()\n    writer.writerows(statistics)\nprint(\'\\n===== DATASET STATISTICS =====\')\nfor row in statistics:\n    print(row)\nprint(\'\\n===== ABLATION VALIDATION =====\')\nprint(\'25% subset contained in 50%: PASS\')\nprint(\'50% subset contained in 100%: PASS\')\nprint(\'Both classes in all subsets: PASS\')\nprint(\'Training group integrity: PASS\')\nprint(\'Evaluation group separation: PASS\')\nprint(\'Training/evaluation overlap: NONE\')\nprint(\'Fixed validation set: 166 images\')\nprint(\'Fixed test set: 166 images\')\nprint(\'Random seed: 42\')\nprint(\'Output folder:\', output)\nprint(\'Dataset statistics:\', root / \'dataset_statistics.csv\')\nprint(\'Original images and labels unchanged.\')\nprint(\'Subset generation completed.\')\nprint(\'Release status: PROVISIONAL\')\nprint(\'===== BATCH 24 COMPLETE =====\')'


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "dataset",
        nargs="?",
        default="data/provisional_dataset_v1"
    )

    parser.add_argument(
        "--integrity",
        type=Path,
        default=(
            Path(__file__).resolve().parents[1]
            / "results/dataset_v1/dataset_integrity.json"
        )
    )

    parser.add_argument(
        "--validator",
        type=Path,
        default=(
            Path(__file__).resolve().parent
            / "validate_exported_dataset.py"
        )
    )

    args = parser.parse_args()

    root = Path(args.dataset).resolve()
    reference = args.integrity.resolve()
    validator = args.validator.resolve()

    require(root.is_dir(), "Dataset directory missing")
    require(reference.is_file(), "Integrity reference missing")
    require(validator.is_file(), "Dataset validator missing")

    integrity = json.loads(reference.read_text())

    frozen = {
        "split_manifest.csv":
            integrity["master_manifest_sha256"],
        **integrity["subset_manifest_sha256"],
        **integrity["image_sha256"],
        **integrity["label_sha256"]
    }

    outputs = [
        f"ablations/train_{p}.txt"
        for p in (25, 50, 100)
    ] + [
        f"ablations/train_{p}_manifest.csv"
        for p in (25, 50, 100)
    ] + [
        "ablations/ablation_statistics.csv",
        "ablations/ablation_statistics.json",
        "dataset_statistics.csv"
    ]

    for relative in frozen:
        path = root / relative

        require(
            path.resolve() == path
            and path.is_relative_to(root),
            "Unsafe dataset path: " + relative
        )

        require(
            path.is_file(),
            "Missing dataset file: " + relative
        )

    for relative in outputs:
        path = root / relative

        require(
            path.resolve() == path
            and path.is_relative_to(root),
            "Unsafe output path: " + relative
        )

        require(
            path.parent.is_dir(),
            "Missing output directory: " + relative
        )

    with tempfile.TemporaryDirectory(
        prefix="ablation_reproduction_"
    ) as temporary:

        workspace = Path(temporary).resolve()
        staged = workspace / "dataset"

        shutil.copytree(root, staged)

        # Rebase the temporary dataset configuration.
        import yaml

        config_path = staged / "data.yaml"
        config = yaml.safe_load(config_path.read_text())
        config["path"] = str(staged)

        config_path.write_text(
            yaml.safe_dump(config, sort_keys=False)
        )

        # Validate a fresh copy, not a historical PASS report.
        report_path = staged / "validation_report.json"
        report_path.unlink(missing_ok=True)

        command = [sys.executable]

        if sys.flags.optimize:
            command.append("-O")

        result = subprocess.run(
            command + [
                str(validator),
                str(staged),
                "--integrity",
                str(reference)
            ],
            capture_output=True,
            text=True
        )

        require(
            result.returncode == 0,
            "Fresh dataset validation failed:\n"
            + result.stdout + result.stderr
        )

        report = json.loads(report_path.read_text())

        require(
            report["technical_validation"] == "PASS"
            and report["trusted_integrity_validation"] == "PASS"
            and not report["errors"],
            "Fresh trusted validation did not pass"
        )

        print("Fresh trusted dataset validation: PASS")

        algorithm_path = workspace / "selection.py"
        algorithm_path.write_text(ALGORITHM)

        result = subprocess.run(
            command + [
                str(algorithm_path),
                str(staged)
            ],
            capture_output=True,
            text=True
        )

        require(
            result.returncode == 0,
            "Deterministic selection failed:\n"
            + result.stdout + result.stderr
        )

        for relative, expected in frozen.items():
            require(
                digest(staged / relative) == expected,
                "Frozen dataset mismatch: " + relative
            )

            require(
                digest(root / relative) == expected,
                "Original dataset mismatch: " + relative
            )

        summaries = json.loads(
            (
                staged
                / "ablations/ablation_statistics.json"
            ).read_text()
        )

        expected = {
            25: (194, 200, 7),
            50: (388, 395, 14),
            100: (775, 797, 28)
        }

        require(
            len(summaries) == 3,
            "Incorrect number of ablation summaries"
        )

        for summary in summaries:
            p = summary["experiment_percentage"]

            actual = (
                summary["training_images"],
                summary["upright_boxes"],
                summary["fallen_boxes"]
            )

            require(
                actual == expected[p],
                "Unexpected ablation statistics"
            )

            require(
                summary["validation_images"] == 166
                and summary["test_images"] == 166
                and summary["random_seed"] == 42,
                "Evaluation or seed mismatch"
            )

        # Preserve frozen manifests and publish only
        # generated lists and statistics after validation.
        for relative in outputs:
            if relative in frozen:
                continue

            (root / relative).write_bytes(
                (staged / relative).read_bytes()
            )

        print("Exact frozen subset reproduction: PASS")
        print("All dataset checksums preserved: PASS")
        print("Fixed evaluation partitions: PASS")
        print("Random seed: 42")
        print("Training subsets: 194 / 388 / 775")
        print("Release status: PROVISIONAL")
        print("Ablation preparation: PASS")


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("Ablation preparation: FAIL")
        raise SystemExit(1)
