
import torch
import json
from pathlib import Path

from evaluation.evaluate import evaluate_predictions


# Ground-truth annotations:
# One upright scooter and one fallen scooter.

targets = [{
    "boxes": torch.tensor([
        [10., 10., 100., 100.],
        [150., 150., 250., 250.]
    ]),
    "labels": torch.tensor([0, 1])
}]

test_results = []


def run_test(name, predictions, expected):

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    results = evaluate_predictions(
        predictions,
        targets
    )

    actual = results["map_50_95"]

    passed = (
        abs(actual - expected) < 0.001
        and abs(results["map_50"] - expected) < 0.001
    )

    test_results.append({
        "test": name,
        "expected": expected,
        "actual_map_50": results["map_50"],
        "actual_map_50_95": actual,
        "status": "PASS" if passed else "FAIL"
    })

    print("Expected:", expected)
    print("Actual:", actual)
    print("Status:", "PASS" if passed else "FAIL")


# TEST 1: Perfect predictions

run_test(
    "Perfect predictions",
    [{
        "boxes": targets[0]["boxes"].clone(),
        "scores": torch.tensor([0.99, 0.98]),
        "labels": torch.tensor([0, 1])
    }],
    expected=1.0
)


# TEST 2: Incorrect bounding boxes

run_test(
    "Incorrect bounding boxes",
    [{
        "boxes": torch.tensor([
            [300., 300., 400., 400.],
            [450., 450., 550., 550.]
        ]),
        "scores": torch.tensor([0.99, 0.98]),
        "labels": torch.tensor([0, 1])
    }],
    expected=0.0
)


# TEST 3: Incorrect class predictions

run_test(
    "Incorrect classifications",
    [{
        "boxes": targets[0]["boxes"].clone(),
        "scores": torch.tensor([0.99, 0.98]),
        "labels": torch.tensor([1, 0])
    }],
    expected=0.0
)


# TEST 4: No detections

run_test(
    "Empty predictions",
    [{
        "boxes": torch.empty((0, 4)),
        "scores": torch.empty(0),
        "labels": torch.empty(
            0, dtype=torch.int64
        )
    }],
    expected=0.0
)


# TEST 5: Only one class detected correctly

run_test(
    "Partial detection",
    [{
        "boxes": targets[0]["boxes"][:1].clone(),
        "scores": torch.tensor([0.99]),
        "labels": torch.tensor([0])
    }],
    expected=0.5
)


# Save verification results

print("\n" + "=" * 50)
print("EVALUATOR VERIFICATION SUMMARY")
print("=" * 50)

for result in test_results:

    print(
        f"{result['test']}: "
        f"{result['status']}"
    )

passed_count = sum(
    r["status"] == "PASS"
    for r in test_results
)

print(
    f"\nPassed: {passed_count}"
    f"/{len(test_results)}"
)

output = Path(
    "runs/eval/evaluator_sanity_tests.json"
)

output.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(output, "w") as file:
    json.dump(test_results, file, indent=4)

print(f"Results saved to: {output}")

if passed_count != len(test_results):
    raise SystemExit("Some tests failed.")

print("\nALL EVALUATOR TESTS PASSED")
