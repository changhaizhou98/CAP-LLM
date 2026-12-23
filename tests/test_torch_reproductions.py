import torch
from torch import nn

from cap_llm.layers import CAPPackedLinear, apply_cap_compression


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 3)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(3, 2)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def test_cap_replaces_linear_layers_with_low_rank_sparse_modules():
    torch.manual_seed(0)
    model = TinyBlock()
    compressed = apply_cap_compression(model, {"fc1": 9, "fc2": 7}, inplace=False, max_iter=60)
    output = compressed(torch.randn(5, 4))

    assert isinstance(compressed.fc1, CAPPackedLinear)
    assert isinstance(compressed.fc2, CAPPackedLinear)
    assert compressed.fc1.parameter_count <= 9
    assert compressed.fc2.parameter_count <= 7
    assert output.shape == (5, 2)
    assert isinstance(model.fc1, nn.Linear)
