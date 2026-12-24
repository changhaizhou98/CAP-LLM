"""Direct checks of Eqs. 9-17, independent of archived measurements."""

import numpy as np
import pytest

from cap_llm import core


def test_projection_uses_candidate_costs_and_box_constraints():
    # z = [0.9, 0.8, 0.7]. With cost [4,1,1] and K=3 the multiplier
    # is (5.1-3)/18. A proportional rescale would give a different answer.
    z = np.array([0.9, 0.8, 0.7])
    c = np.array([4.0, 1.0, 1.0])
    p = core._project_probabilities(z, c, 3)
    np.testing.assert_allclose(p, z - (2.1 / 18) * c)
    assert p @ c <= 3 and p @ c == pytest.approx(3)
    np.testing.assert_allclose(
        core._project_probabilities(np.array([-2.0, 1.1, 4.0]), c, 1), [0.0, 0.0, 1.0]
    )


def test_ema_score_function_and_deterministic_decision(monkeypatch):
    # One rank direction costs four. The other four choices cost one each.
    rpca = core.RPCAResult(np.diag([4.0, 0.0]), np.ones((2, 2)), 1, 0.0)
    monkeypatch.setattr(core, "robust_pca", lambda *args, **kwargs: rpca)
    calls = []

    def loss(comps):
        c = comps["w"]
        assert np.array_equal(c.rank_mask[1:], np.array([False]))
        mask = np.r_[c.rank_mask[:1], c.sparse_mask.ravel()]
        calls.append(mask)
        return float(np.dot([0.1, 0.4, 0.2, 0.5, 0.3], ~mask))

    result = core.optimize_global_rank_sparsity_for_matrices(
        {"w": rpca.low_rank + rpca.sparse},
        total_budget=6,
        evaluator=loss,
        learning_rate=0.01,
        policy_steps=1,
        samples_per_step=3,
        seed=14,
    )
    rng = np.random.default_rng(14)
    masks = rng.random((4, 5)) < 0.5
    np.testing.assert_array_equal(calls[:-1], masks)
    losses = (~masks) @ np.array([0.1, 0.4, 0.2, 0.5, 0.3])
    mean = losses[0]
    gradient = np.zeros(5)
    for mask, value in zip(masks[1:], losses[1:], strict=True):
        mean = 0.9 * mean + 0.1 * value
        gradient += (value - mean) * (mask - 0.5) / (0.25 + 1e-8)
    p = 0.5 - 0.01 * gradient / 3
    np.testing.assert_allclose(result.probabilities["w"], p, rtol=1e-10)
    assert result.history[0].baseline == pytest.approx(mean)
    assert result.history[0].loss == pytest.approx(losses[1:].mean())
    assert result.history[0].expected_parameters <= 6
    costs = np.array([4, 1, 1, 1, 1])
    expected = np.zeros(5, dtype=bool)
    for i in np.argsort(-p):
        if int(expected @ costs) + costs[i] <= 6:
            expected[i] = True
    np.testing.assert_array_equal(calls[-1], expected)
    assert result.final_loss == pytest.approx(np.dot([0.1, 0.4, 0.2, 0.5, 0.3], ~expected))
    assert result.parameter_count == expected @ costs


def test_factors_share_each_singular_value_equally():
    d = core.RPCAResult(np.diag([16.0, 9.0, 4.0]), np.zeros((3, 3)), 1, 0.0)
    compressed = core._compression_from_selection(d, np.array([True, False, True]))
    left, right = compressed.factors
    np.testing.assert_allclose(np.linalg.norm(left, axis=0), [4.0, 2.0])
    np.testing.assert_allclose(np.linalg.norm(right, axis=1), [4.0, 2.0])
    np.testing.assert_allclose(left @ right, np.diag([16.0, 0.0, 4.0]))


def test_global_order_does_not_depend_on_mapping_insertion_order():
    a = np.arange(1.0, 13.0).reshape(4, 3)
    kw = {"total_budget": 11, "policy_steps": 4, "samples_per_step": 3, "seed": 21}
    x = core.optimize_global_rank_sparsity_for_matrices({"b": a, "a": a.T}, **kw)
    y = core.optimize_global_rank_sparsity_for_matrices({"a": a.T, "b": a}, **kw)
    assert x.selected_candidates == y.selected_candidates
    assert all(t.expected_parameters <= 11 for t in x.history)
    assert sum(c.cost for c in x.selected_candidates) == x.parameter_count <= 11
