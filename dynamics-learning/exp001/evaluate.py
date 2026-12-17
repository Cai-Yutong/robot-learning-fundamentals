"""Evaluate the best validation checkpoint on the reserved 1000 test samples."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from model import MLP
from validate_dataset import check_data_structure, check_data_integrity

BASE_DIR = Path(__file__).resolve().parent


def evaluate(run_dir=BASE_DIR / "runs" / "mlp_2_8_1", data_path=None,
             batch_size=128, device="auto", tolerance=0.01, plot_path=None):
    """Return test metrics without training or selecting a model on test data."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    run_dir = Path(run_dir)
    checkpoint_path = run_dir / "best_model.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    data_path = Path(data_path) if data_path is not None else Path(config["data_path"])
    data_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
    if data_hash != config["data_sha256"]:
        raise ValueError("Dataset differs from the file used during training")
    payload = torch.load(data_path, map_location="cpu", weights_only=True)
    dataset = TensorDataset(payload["inputs"], payload["targets"])
    check_data_structure(dataset, payload["metadata"])
    if any(count for counts in check_data_integrity(dataset).values() for count in counts.values()):
        raise ValueError("Dataset contains non-finite values")

    splits = torch.load(run_dir / "split_indices.pt", map_location="cpu", weights_only=True)
    all_indices = []
    for name, size in (("train", 8000), ("validation", 1000), ("test", 1000)):
        indices = splits[name]
        if not isinstance(indices, list) or len(indices) != size:
            raise ValueError(f"Invalid {name} split size")
        if any(type(i) is not int or not 0 <= i < len(dataset) for i in indices):
            raise ValueError(f"Invalid {name} indices")
        all_indices.extend(indices)
    if len(dataset) != 10000 or len(set(all_indices)) != 10000:
        raise ValueError("Splits must be disjoint and cover all 10000 samples")
    # Confirm that the saved partition matches the training seed and algorithm.
    expected = torch.randperm(10000, generator=torch.Generator().manual_seed(config["seed"])).tolist()
    if all_indices != expected:
        raise ValueError("Saved split indices do not match the training configuration")

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; select --device cpu")
    model = MLP().to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    loader = DataLoader(Subset(dataset, splits["test"]), batch_size=batch_size,
                        shuffle=False, num_workers=0)
    predictions, targets = [], []
    with torch.inference_mode():
        for inputs, target in loader:
            prediction = model(inputs.to(device)).cpu()
            if prediction.shape != target.shape or not torch.isfinite(prediction).all():
                raise ValueError("Invalid prediction shape or non-finite predictions")
            predictions.append(prediction)
            targets.append(target)
    # Both tensors are [1000, 1]; float64 improves metric accumulation precision.
    predictions = torch.cat(predictions).double()
    targets = torch.cat(targets).double()
    error = predictions - targets
    mse = error.square().mean().item()
    total_variation = (targets - targets.mean()).square().sum().item()
    report = {
        "test_samples": len(targets), "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_validation_mse": checkpoint["validation_mse"],
        "test_mse": mse, "test_rmse": mse ** 0.5,
        "accuracy_tolerance_m_per_s": tolerance,
        "accuracy_definition": "abs(prediction - ground_truth) <= tolerance",
        "test_correct_count": int((error.abs() <= tolerance).sum()),
        "test_accuracy": (error.abs() <= tolerance).double().mean().item(),
        "test_mae": error.abs().mean().item(),
        "test_max_absolute_error": error.abs().max().item(),
        "test_r2": 1 - error.square().sum().item() / total_variation if total_variation > 0 else None,
        "units": {"mse": "(m/s)^2", "rmse_mae_max_error": "m/s", "r2": "dimensionless"},
        "device": str(device), "torch_version": str(torch.__version__),
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "data_sha256": data_hash,
        "split_sha256": hashlib.sha256((run_dir / "split_indices.pt").read_bytes()).hexdigest(),
    }
    if plot_path is not None:
        save_plots(predictions, targets, tolerance, Path(plot_path))
        report["plot_path"] = str(Path(plot_path).resolve())
    return report


def save_plots(predictions, targets, tolerance, path):
    """Flatten [N, 1] tensors for plotting; sample rank is not time."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    predicted = predictions.flatten().numpy()
    actual = targets.flatten().numpy()
    errors = predicted - actual
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    low, high = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
    axes[0].scatter(actual, predicted, s=12, alpha=0.5)
    axes[0].plot([low, high], [low, high], "k--", label="Ideal prediction")
    axes[0].set(xlabel="Ground truth (m/s)", ylabel="Prediction (m/s)",
                title="Prediction vs ground truth")
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].legend()
    order = actual.argsort()
    axes[1].plot(actual[order], label="Ground truth", linewidth=2)
    axes[1].scatter(range(len(actual)), predicted[order], s=8, alpha=0.5,
                    color="tab:orange", label="Prediction")
    axes[1].set(xlabel="Sample rank (sorted by truth; not time)",
                ylabel="Velocity (m/s)", title="All test samples")
    axes[1].legend()
    axes[2].hist(errors, bins=40, edgecolor="white")
    axes[2].axvline(0, color="black", linestyle="--", label="Zero error")
    axes[2].axvline(-tolerance, color="tab:red", linestyle=":",
                   label=f"Tolerance: +/- {tolerance:g} m/s")
    axes[2].axvline(tolerance, color="tab:red", linestyle=":")
    accuracy = (abs(errors) <= tolerance).mean()
    axes[2].set(xlabel="Prediction - ground truth (m/s)", ylabel="Sample count",
                title=f"Error distribution | accuracy: {accuracy:.1%}")
    axes[2].legend()
    for ax in axes:
        ax.grid(alpha=0.2)
    try:
        with path.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=180)
    finally:
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=BASE_DIR / "runs" / "mlp_2_8_1")
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--tolerance", type=float, default=0.01, help="Absolute error tolerance in m/s")
    parser.add_argument("--plot-output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.run_dir / "test_metrics.json"
    if output.exists():
        raise FileExistsError(f"Report already exists: {output}; choose another --output")
    plot_output = args.plot_output or output.with_name(output.stem + "_plots.png")
    if plot_output.exists():
        raise FileExistsError(f"Plot already exists: {plot_output}; choose another --plot-output")
    report = evaluate(args.run_dir, args.data_path, args.batch_size, args.device,
                      args.tolerance, plot_output)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Saved test metrics to {output}")
