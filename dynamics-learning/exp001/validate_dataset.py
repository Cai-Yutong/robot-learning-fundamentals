"""Validate saved velocity transitions without modifying the dataset."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

from dataset_generate import generate_dataset


def check_data_structure(dataset, metadata):
    """Require inputs [N, 2] and targets [N, 1] in the documented order."""
    if not isinstance(dataset, TensorDataset) or len(dataset.tensors) != 2:
        raise ValueError("Expected a TensorDataset containing inputs and targets")
    if not isinstance(metadata, dict):
        raise ValueError("Metadata must be a dictionary")
    required = {"num_samples", "input_columns", "target_columns", "mass",
                "delta_t", "force_range", "velocity_range", "seed", "dtype",
                "torch_version"}
    missing = required - metadata.keys()
    if missing:
        raise ValueError(f"Missing metadata keys: {sorted(missing)}")
    n = metadata["num_samples"]
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("num_samples must be a positive integer")
    inputs, targets = dataset.tensors
    if inputs.shape != (n, 2) or targets.shape != (n, 1):
        raise ValueError(f"Expected [{n}, 2] and [{n}, 1]; got {inputs.shape}, {targets.shape}")
    if metadata["input_columns"] != ["force", "velocity"]:
        raise ValueError("Expected input columns [force, velocity]")
    if metadata["target_columns"] != ["next_velocity"]:
        raise ValueError("Expected target column [next_velocity]")
    if metadata["dtype"] != "float32" or any(t.dtype != torch.float32 for t in dataset.tensors):
        raise ValueError("Expected float32 tensors and metadata")
    for name in ("mass", "delta_t"):
        value = metadata[name]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name in ("force_range", "velocity_range"):
        bounds = metadata[name]
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError(f"{name} must contain two bounds")
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in bounds) or bounds[0] >= bounds[1]:
            raise ValueError(f"Invalid bounds for {name}")
    seed = metadata["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or not -(2**63) <= seed < 2**64:
        raise ValueError("seed is outside the supported integer range")


def check_data_integrity(dataset):
    """Count non-finite elements separately for each tensor."""
    return {
        name: {"nan_count": int(torch.isnan(tensor).sum()),
               "inf_count": int(torch.isinf(tensor).sum())}
        for name, tensor in zip(("inputs", "targets"), dataset.tensors)
    }


def check_data_consistency(dataset, metadata, atol=1e-6, rtol=1e-5):
    """Compare against the physical formula in float64 to limit reference rounding."""
    inputs, targets = (tensor.double() for tensor in dataset.tensors)
    # Slices preserve [N, 1], avoiding accidental broadcasting to [N, N].
    expected = inputs[:, 1:2] + inputs[:, 0:1] / metadata["mass"] * metadata["delta_t"]
    error = (targets - expected).abs()
    invalid = error > (atol + rtol * expected.abs())
    return {"mae": error.mean().item(), "max_absolute_error": error.max().item(),
            "invalid_sample_count": int(invalid.sum()),
            "invalid_sample_ratio": invalid.double().mean().item(),
            "atol": atol, "rtol": rtol}


def check_duplicates(dataset):
    """Count exact repeated rows beyond their first occurrence."""
    inputs, targets = dataset.tensors
    n = len(dataset)
    input_duplicates = n - torch.unique(inputs, dim=0).shape[0]
    row_duplicates = n - torch.unique(torch.cat((inputs, targets), dim=1), dim=0).shape[0]
    return {"duplicate_input_count": input_duplicates,
            "duplicate_row_count": row_duplicates,
            "duplicate_row_ratio": row_duplicates / n}


def statistical_analysis(dataset):
    """Report population statistics for columns [force, velocity, next_velocity]."""
    values = torch.cat(dataset.tensors, dim=1).double()  # [N, 3]
    centered = values - values.mean(dim=0)
    return {"columns": ["force", "velocity", "next_velocity"],
            "mean": values.mean(dim=0).tolist(),
            "min": values.amin(dim=0).tolist(),
            "max": values.amax(dim=0).tolist(),
            "variance": values.var(dim=0, correction=0).tolist(),
            "covariance": (centered.T @ centered / len(dataset)).tolist()}


def validate_dataset(dataset, metadata, atol=1e-6, rtol=1e-5):
    if not all(math.isfinite(t) and t >= 0 for t in (atol, rtol)):
        raise ValueError("Tolerances must be finite and nonnegative")
    check_data_structure(dataset, metadata)
    integrity = check_data_integrity(dataset)
    report = {"passed": False, "structure": "passed", "integrity": integrity}
    if any(count for counts in integrity.values() for count in counts.values()):
        return report  # Non-finite values make subsequent statistics meaningless.
    consistency = check_data_consistency(dataset, metadata, atol, rtol)
    inputs, _ = dataset.tensors
    ranges = {}
    for column, name in enumerate(("force_range", "velocity_range")):
        low, high = metadata[name]
        ranges[name] = int(((inputs[:, column] < low) | (inputs[:, column] >= high)).sum())
    regenerated, _ = generate_dataset(**{key: metadata[key] for key in (
        "num_samples", "mass", "delta_t", "force_range", "velocity_range", "seed")})
    matches = all(torch.equal(a, b) for a, b in zip(dataset.tensors, regenerated.tensors))
    report.update({
        "consistency": consistency,
        "out_of_range_counts": ranges,
        "duplicates": check_duplicates(dataset),
        "statistics": statistical_analysis(dataset),
        "reproducibility": {"exact_match": matches,
                            "saved_torch_version": metadata["torch_version"],
                            "current_torch_version": str(torch.__version__)},
        "passed": consistency["invalid_sample_count"] == 0 and not any(ranges.values()) and matches,
    })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path,
                        default=Path(__file__).resolve().parent / "data" / "velocity_dataset.pt")
    args = parser.parse_args()
    try:
        payload = torch.load(args.path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or not {"inputs", "targets", "metadata"} <= payload.keys():
            raise ValueError("Expected saved inputs, targets, and metadata")
        inputs, targets = payload["inputs"], payload["targets"]
        if not all(isinstance(t, torch.Tensor) and t.ndim == 2 for t in (inputs, targets)):
            raise ValueError("Inputs and targets must be rank-2 tensors")
        if inputs.shape[0] != targets.shape[0]:
            raise ValueError("Inputs and targets must have equal sample counts")
        report = validate_dataset(TensorDataset(inputs, targets), payload["metadata"])
    except (ValueError, TypeError, RuntimeError, OSError) as error:
        report = {"passed": False, "error": str(error)}
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
