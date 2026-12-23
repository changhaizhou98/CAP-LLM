import numpy as np

from cap_llm import compress_global_rank_sparsity, optimize_global_rank_sparsity, robust_pca


def test_cap_rpca_and_budgeted_compression_return_valid_matrix():
    low_rank = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    sparse = np.zeros_like(low_rank)
    sparse[0, 1] = 5.0
    matrix = low_rank + sparse

    result = robust_pca(matrix, max_iter=80, tol=1e-4)
    compressed = compress_global_rank_sparsity(matrix, budget=8, max_iter=80)

    assert result.low_rank.shape == matrix.shape
    assert result.sparse.shape == matrix.shape
    assert compressed.reconstructed.shape == matrix.shape
    assert compressed.parameter_count <= 8


def test_cap_policy_search_returns_feasible_global_rank_sparse_solution():
    low_rank = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]])
    sparse = np.zeros_like(low_rank)
    sparse[0, 2] = 4.0
    sparse[2, 0] = -3.0
    matrix = low_rank + sparse

    result = optimize_global_rank_sparsity(
        matrix,
        budget=9,
        max_iter=80,
        policy_steps=40,
        samples_per_step=6,
        learning_rate=0.15,
        seed=7,
    )

    assert result.compression.parameter_count <= 9
    assert result.compression.reconstructed.shape == matrix.shape
    assert len(result.history) == 40
    assert result.best_reward >= result.history[0].reward
