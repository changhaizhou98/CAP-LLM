"""Measure approximation error and storage for a two-layer CPU model."""

import json

import torch
from torch import nn
from torch.nn.functional import mse_loss

from cap_llm.layers import CAPPackedLinear, run_cap_compression


def main():
    torch.manual_seed(29)
    torch.set_num_threads(1)
    model = nn.Sequential(
        nn.Linear(24, 32, bias=False), nn.GELU(), nn.Linear(32, 16, bias=False)
    ).eval()
    with torch.no_grad():
        # Deliberately structured input weights make both parts of RPCA visible.
        for m in (model[0], model[2]):
            rows, cols = m.weight.shape
            signal = torch.randn(rows, 3) @ torch.randn(3, cols) / cols**0.5
            residual = torch.randn_like(signal) * (torch.rand_like(signal) < 0.04)
            m.weight.copy_(signal + residual)
        calibration = torch.randn(48, 24)
        held_out = torch.randn(64, 24)
        targets = model(calibration)

    def calibration_loss(candidate, batch):
        inputs, expected = batch
        return mse_loss(candidate(inputs), expected)

    budget = 320
    result = run_cap_compression(
        model,
        total_budget=budget,
        calibration_batches=[(calibration, targets)],
        loss_fn=calibration_loss,
        max_iter=80,
        policy_steps=60,
        samples_per_step=16,
        learning_rate=0.001,
        seed=11,
    )
    selected = result.compressed_model.eval()
    layers = [m for m in selected.modules() if isinstance(m, CAPPackedLinear)]
    values = sum(
        m.low_rank_left.numel() + m.low_rank_right.numel() + m.sparse_values.numel() for m in layers
    )
    with torch.no_grad():
        report = {
            "data": "synthetic_low_rank_plus_sparse_weights",
            "calibration_samples": len(calibration),
            "test_samples": len(held_out),
            "budgeted_values": budget,
            "retained_values": values,
            "dense_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
            "packed_bytes_including_indices": sum(
                b.numel() * b.element_size() for b in selected.buffers()
            ),
            "layers": [{"rank": m.rank, "sparse_values": m.sparse_entries} for m in layers],
            "calibration_mse": result.global_result.final_loss,
            "test_mse": mse_loss(selected(held_out), model(held_out)).item(),
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
