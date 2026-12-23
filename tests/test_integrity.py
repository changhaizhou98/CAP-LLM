import numpy as np
import pytest
import torch
from torch import nn

from cap_llm import CAPCompression, cap_compress, optimize_global_rank_sparsity_for_matrices
from cap_llm.data import build_text_calibration_batches, causal_lm_loss
from cap_llm.layers import CAPPackedLinear, build_cap_calibration_evaluator, collect_cap_targets


def test_roundoff_cannot_create_unbudgeted_factors():
    low = np.outer(np.arange(1.0, 17), np.linspace(0.1, 1.1, 16))
    compression = CAPCompression(
        low, np.zeros_like(low), np.array([True] + [False] * 15), np.zeros_like(low, dtype=bool), 32
    )
    layer = CAPPackedLinear.from_compression(nn.Linear(16, 16, bias=False), compression)
    assert layer.rank == 1
    assert layer.low_rank_left.numel() + layer.low_rank_right.numel() == layer.parameter_count == 32
    np.testing.assert_allclose(layer.reconstructed_weight().numpy(), low, rtol=1e-5)


@pytest.mark.parametrize("backend", ["torch", "numpy"])
def test_packed_cost_includes_real_indices_and_deployed_rank(backend):
    torch.manual_seed(22)
    model = nn.Sequential(nn.Linear(13, 10, bias=False), nn.Linear(10, 7, bias=False))
    res = cap_compress(model=model, budget=102, rpca_backend=backend, device="cpu", seed=1)
    kept = sum(
        m.low_rank_left.numel() + m.low_rank_right.numel() + m.sparse_entries for m in res.model
    )
    assert kept == res.summary["parameter_count"] <= 102
    assert (
        sum(t.numel() * t.element_size() for t in res.model.buffers())
        == res.summary["packed_bytes_excluding_bias"]
    )
    assert res.summary["loss_source"] == "mean_relative_frobenius_error"
    for n, m in res.model.named_children():
        np.testing.assert_allclose(
            m.reconstructed_weight().numpy(),
            res.method_result.global_result.compressions[n].reconstructed,
            atol=1e-6,
        )


def test_empty_weights_still_use_the_supplied_loss():
    result = optimize_global_rank_sparsity_for_matrices(
        {"z": np.zeros((3, 2))}, total_budget=3, evaluator=lambda _: 7.5
    )
    assert result.best_loss == 7.5 and result.parameter_count == 0
    with pytest.raises(ValueError, match="finite"):
        optimize_global_rank_sparsity_for_matrices(
            {"z": np.eye(2)}, total_budget=3, evaluator=lambda _: float("nan")
        )


def test_causal_loss_uses_unpadded_next_token_counts():
    class Dummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(2, 2)

        def forward(self, input_ids, attention_mask, labels):
            return {"loss": input_ids[0, 0].float()}

    model = Dummy()
    batches = build_text_calibration_batches(
        lambda s, **_: {"input_ids": list(map(int, s))}, ["12", "3456"], max_length=8, batch_size=1
    )
    assert batches[0]["labels"].tolist() == [[1, 2, -100, -100, -100, -100, -100, -100]]
    scorer = build_cap_calibration_evaluator(
        model, collect_cap_targets(model), batches, causal_lm_loss
    )
    assert scorer({}) == 2.5
    assert model.training


def test_evaluation_failure_restores_model():
    model = nn.Sequential(nn.Linear(3, 2))
    original = model[0]
    targets = collect_cap_targets(model)

    def fail(*_):
        raise RuntimeError("evaluation failed")

    scorer = build_cap_calibration_evaluator(model, targets, [None], fail)
    with pytest.raises(RuntimeError, match="evaluation failed"):
        scorer({"0": targets[0].identity_compression()})
    assert model[0] is original and model.training
