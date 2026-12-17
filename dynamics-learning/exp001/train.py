"""Train the velocity MLP and validate it; reserve the test split untouched."""

import os

# Required by deterministic CUDA matrix operations; set before CUDA initialization.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from model import MLP
from validate_dataset import check_data_structure, check_data_integrity


BASE_DIR = Path(__file__).resolve().parent


def train(
    data_path=BASE_DIR / "data" / "velocity_dataset.pt",
    output_dir=BASE_DIR / "runs" / "mlp_2_8_1",
    epochs=100,
    batch_size=128,
    learning_rate=1e-3,
    seed=42,
    device="cuda",
):
    """Return the final model and epoch history; save the best validation checkpoint.

    Both predictions and targets have shape [B, 1]. Loss is mean squared
    velocity error, with units (m/s)^2. The test split is never evaluated.
    """
    if epochs <= 0 or batch_size <= 0 or not 0 < learning_rate < float("inf"):
        raise ValueError("epochs, batch_size, and learning_rate must be positive")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run in a GPU environment or explicitly select --device cpu.")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False

    data_path = Path(data_path)
    payload = torch.load(data_path, map_location="cpu", weights_only=True)
    dataset = TensorDataset(payload["inputs"], payload["targets"])
    check_data_structure(dataset, payload["metadata"])
    integrity = check_data_integrity(dataset)
    if any(count for counts in integrity.values() for count in counts.values()):
        raise ValueError("Dataset contains non-finite values")
    if len(dataset) != 10_000:
        raise ValueError("Expected exactly 10000 samples for the 8000/1000/1000 split")
    train_set, val_set, test_set = random_split(
        dataset, [8000, 1000, 1000], generator=torch.Generator().manual_seed(seed)
    )
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed + 1),
        num_workers=0, pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=device.type == "cuda",
    )
    model = MLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
        "seed": seed, "device": str(device), "optimizer": "Adam", "loss": "MSE",
        "architecture": [2, 8, 1], "activation": "ReLU",
        "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "data_path": str(data_path.resolve()),
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "dataset_metadata": payload["metadata"],
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    torch.save({"train": train_set.indices, "validation": val_set.indices,
                "test": test_set.indices}, output_dir / "split_indices.pt")

    history = []
    best_val_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        train_error_sum = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(inputs)
            loss = criterion(predictions, targets)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            # Weight each batch by its size, including the smaller final batch.
            train_error_sum += loss.item() * inputs.shape[0]

        model.eval()
        val_error_sum = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                loss = criterion(model(inputs), targets)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite validation loss at epoch {epoch}")
                val_error_sum += loss.item() * inputs.shape[0]
        train_loss = train_error_sum / len(train_set)
        val_loss = val_error_sum / len(val_set)
        history.append({"epoch": epoch, "train_mse": train_loss, "validation_mse": val_loss})
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "validation_mse": val_loss, "config": config},
                       output_dir / "best_model.pt")
        (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"Epoch {epoch:03d}/{epochs} | train MSE: {train_loss:.6f} | validation MSE: {val_loss:.6f}")
    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=BASE_DIR / "data" / "velocity_dataset.pt")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "runs" / "mlp_2_8_1")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    train(**vars(parser.parse_args()))
