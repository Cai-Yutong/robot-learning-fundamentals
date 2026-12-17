"""A 2 -> 8 -> 1 MLP for scalar next-velocity regression."""

import torch
from torch import nn


class MLP(nn.Module):
    """Map inputs [batch_size, 2] in [force, velocity] order to [batch_size, 1].

    Set torch.manual_seed before constructing the model to reproduce initialization.
    """

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # Keep the final dimension so predictions match targets [batch_size, 1].
        return self.network(inputs)
