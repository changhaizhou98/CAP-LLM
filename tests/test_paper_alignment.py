import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)

from cap_llm import optimize_global_rank_sparsity_for_matrices
from cap_llm.layers import apply_global_cap_compression


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 3)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(3, 2)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def test_cap_global_optimizer_allocates_one_budget_across_matrices():
    matrices = {
        "a": np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]]),
        "b": np.array([[4.0, 0.0, 0.0], [0.0, 0.2, 0.0]]),
    }

    result = optimize_global_rank_sparsity_for_matrices(
        matrices,
        total_budget=12,
        max_iter=60,
        policy_steps=8,
        samples_per_step=4,
        seed=0,
    )

    assert result.parameter_count <= 12
    assert set(result.compressions) == {"a", "b"}
    assert len(result.history) == 8


def test_cap_torch_global_compression_rewrites_linear_layers_under_one_budget():
    torch.manual_seed(0)
    model = TinyBlock()

    compressed = apply_global_cap_compression(
        model,
        total_budget=16,
        max_iter=40,
        policy_steps=6,
        samples_per_step=4,
        seed=0,
    )
    total_parameters = compressed.fc1.parameter_count + compressed.fc2.parameter_count

    assert total_parameters <= 16
    assert compressed(torch.randn(2, 4)).shape == (2, 2)
    assert isinstance(model.fc1, nn.Linear)
