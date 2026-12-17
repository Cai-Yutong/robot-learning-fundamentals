"""Generate scalar velocity transitions under constant force over one time step."""

import math
from pathlib import Path

import torch
from torch.utils.data import TensorDataset


def generate_dataset(
    num_samples: int = 10_000,
    mass: float = 1.0,
    delta_t: float = 0.1,
    force_range: tuple[float, float] = (-10.0, 10.0),
    velocity_range: tuple[float, float] = (-10.0, 10.0),
    seed: int = 42,
) -> tuple[TensorDataset, dict]:
    """Return float32 CPU tensors and the configuration needed to regenerate them.

    Inputs: [N, 2], with columns [force (N), velocity (m/s)].
    Targets: [N, 1], containing next velocity (m/s).
    Mass (kg) and time step (s) are fixed for the entire dataset.
    """
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
        raise ValueError("num_samples must be a positive integer")
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError("mass must be finite and positive")
    if not math.isfinite(delta_t) or delta_t <= 0:
        raise ValueError("delta_t must be finite and positive")
    for name, bounds in (("force_range", force_range), ("velocity_range", velocity_range)):
        if len(bounds) != 2 or not all(math.isfinite(value) for value in bounds):
            raise ValueError(f"{name} must contain two finite bounds")
        if bounds[0] >= bounds[1]:
            raise ValueError(f"{name} must have lower < upper")

    # A local generator leaves the global random state unchanged.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    force = torch.empty((num_samples, 1), dtype=torch.float32).uniform_(
        *force_range, generator=generator
    )
    velocity = torch.empty((num_samples, 1), dtype=torch.float32).uniform_(
        *velocity_range, generator=generator
    )
    next_velocity = velocity + (force / mass) * delta_t
    inputs = torch.cat((force, velocity), dim=1)
    if not torch.isfinite(inputs).all() or not torch.isfinite(next_velocity).all():
        raise ValueError("Parameters produced non-finite float32 values")

    metadata = {
        "num_samples": num_samples,
        "mass": mass,
        "delta_t": delta_t,
        "force_range": list(force_range),
        "velocity_range": list(velocity_range),
        "seed": seed,
        "input_columns": ["force", "velocity"],
        "target_columns": ["next_velocity"],
        "input_units": ["N", "m/s"],
        "target_units": ["m/s"],
        "formula": "next_velocity = velocity + (force / mass) * delta_t",
        "sampling": "independent uniform samples; no observation noise",
        "dtype": "float32",
        "torch_version": str(torch.__version__),
    }
    return TensorDataset(inputs, next_velocity), metadata


if __name__ == "__main__":
    dataset, metadata = generate_dataset()
    inputs, targets = dataset.tensors
    output_path = Path(__file__).resolve().parent / "data" / "velocity_dataset.pt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Refuse to overwrite an existing experimental artifact.
    with output_path.open("xb") as output_file:
        torch.save({"inputs": inputs, "targets": targets, "metadata": metadata}, output_file)
    print(f"Saved dataset to {output_path}")
    print(f"Inputs: {tuple(inputs.shape)}; targets: {tuple(targets.shape)}")
