from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from functools import cached_property

import numpy as np


@dataclass(frozen=True)
class RPCAResult:
    low_rank: np.ndarray
    sparse: np.ndarray
    iterations: int
    residual_norm: float
    decomposition_eps: float = np.finfo(np.float64).eps

    @cached_property
    def svd(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reuse the same singular directions throughout the mask search."""
        return np.linalg.svd(self.low_rank, full_matrices=False)

    @cached_property
    def table(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rows, cols = self.low_rank.shape
        _, singular, _ = self.svd
        # Exclude directions due only to floating-point residuals.
        threshold = max(rows, cols) * self.decomposition_eps * singular[0]
        ranks = np.flatnonzero(singular > threshold)
        entries = np.flatnonzero(self.sparse)
        kinds = np.concatenate(
            [np.zeros(len(ranks), dtype=np.int64), np.ones(len(entries), dtype=np.int64)]
        )
        indices = np.concatenate([ranks, entries])
        values = np.concatenate([singular[ranks], np.abs(self.sparse.ravel()[entries])])
        costs = np.where(kinds == 0, rows + cols, 1)
        return kinds, indices, values, costs, singular


class CAPCandidateKind(str, Enum):
    """Candidate families used by CAP Stage 2 budget allocation."""

    RANK = "rank"
    SPARSE = "sparse"


@dataclass(frozen=True)
class CAPCandidate:
    id: str
    layer: str
    kind: CAPCandidateKind
    local_index: int
    value: float
    cost: int
    shape: tuple[int, int]


@dataclass(frozen=True)
class CAPCandidatePool:
    decompositions: Mapping[str, RPCAResult]
    candidates: tuple[CAPCandidate, ...]

    @property
    def layers(self) -> tuple[str, ...]:
        return tuple(self.decompositions.keys())

    @property
    def total_candidates(self) -> int:
        return len(self.candidates)

    def reconstruct(self, layer: str) -> np.ndarray:
        decomposition = self.decompositions[layer]
        return decomposition.low_rank + decomposition.sparse


@dataclass(frozen=True)
class CAPCompression:
    low_rank: np.ndarray
    sparse: np.ndarray
    rank_mask: np.ndarray
    sparse_mask: np.ndarray
    parameter_count: int
    factors: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def reconstructed(self) -> np.ndarray:
        return self.low_rank + self.sparse


@dataclass(frozen=True)
class CAPPolicyStep:
    step: int
    reward: float
    reconstruction_error: float
    parameter_count: float


@dataclass(frozen=True)
class CAPSearchResult:
    compression: CAPCompression
    best_reward: float
    history: tuple[CAPPolicyStep, ...]


def _shrink(values: np.ndarray, tau: float) -> np.ndarray:
    return np.sign(values) * np.maximum(np.abs(values) - tau, 0.0)


def robust_pca(
    matrix: np.ndarray,
    *,
    lam: float | None = None,
    mu: float | None = None,
    max_iter: int = 200,
    tol: float = 1e-6,
    backend: str = "numpy",
    device: object | None = None,
) -> RPCAResult:
    """ADMM robust PCA: minimize ||L||_* + lam ||S||_1 subject to W=L+S.

    ``backend="numpy"`` (default) runs the float64 CPU implementation.
    ``backend="torch"`` runs the same ADMM recurrence with ``torch.linalg.svd``
    on the resolved device (float32) and returns a numpy ``RPCAResult`` so all
    downstream Stage 2 logic is unchanged.
    """

    if any(v is not None and (not np.isfinite(v) or v <= 0) for v in (lam, mu, tol)):
        raise ValueError("RPCA parameters and tolerance must be finite and positive")
    if max_iter <= 0 or tol <= 0:
        raise ValueError("max_iter and tol must be positive")
    if np.ndim(matrix) != 2 or 0 in np.shape(matrix):
        raise ValueError("matrix must be nonempty and 2D")
    if not np.isfinite(matrix).all():
        raise ValueError("matrix entries must be finite")
    if backend not in ("numpy", "torch"):
        raise ValueError("backend must be 'numpy' or 'torch'")
    if backend == "torch":
        return _robust_pca_torch(matrix, lam=lam, mu=mu, max_iter=max_iter, tol=tol, device=device)

    w = np.asarray(matrix, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError("matrix must be 2D")
    rows, cols = w.shape
    lam = lam if lam is not None else 1.0 / np.sqrt(max(rows, cols))
    mu = mu if mu is not None else rows * cols / (4.0 * np.sum(np.abs(w)) + 1e-12)
    if lam <= 0 or mu <= 0:
        raise ValueError("lam and mu must be positive")

    low_rank = np.zeros_like(w)
    sparse = np.zeros_like(w)
    dual = np.zeros_like(w)
    norm_w = np.linalg.norm(w, ord="fro") + 1e-12

    residual_norm = float("inf")
    for iteration in range(1, max_iter + 1):
        u, sigma, vt = np.linalg.svd(w - sparse + dual / mu, full_matrices=False)
        sigma_shrunk = np.maximum(sigma - 1.0 / mu, 0.0)
        low_rank = (u * sigma_shrunk) @ vt
        sparse = _shrink(w - low_rank + dual / mu, lam / mu)
        residual = w - low_rank - sparse
        dual = dual + mu * residual
        residual_norm = float(np.linalg.norm(residual, ord="fro") / norm_w)
        if residual_norm <= tol:
            break
    return RPCAResult(
        low_rank=low_rank, sparse=sparse, iterations=iteration, residual_norm=residual_norm
    )


@contextmanager
def _fp32_products(value):
    """Keep FP32 factor and residual paths comparable when CUDA defaults to TF32."""
    import torch

    change = value.is_cuda and value.dtype == torch.float32
    if change:
        previous = torch.get_float32_matmul_precision()
        change = previous != "highest"
    if change:
        torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        if change:
            torch.set_float32_matmul_precision(previous)


def _robust_pca_torch(
    matrix: np.ndarray,
    *,
    lam: float | None,
    mu: float | None,
    max_iter: int,
    tol: float,
    device: object | None,
) -> RPCAResult:
    """Torch ADMM robust PCA on the resolved device (float32), numpy result out."""
    import torch

    from cap_llm.device import resolve_device

    resolved = resolve_device(device)
    w = torch.as_tensor(np.asarray(matrix, dtype=np.float32), device=resolved)
    if w.ndim != 2:
        raise ValueError("matrix must be 2D")
    rows, cols = int(w.shape[0]), int(w.shape[1])
    lam_v = lam if lam is not None else 1.0 / float(np.sqrt(max(rows, cols)))
    abs_sum = float(torch.sum(torch.abs(w)).item())
    mu_v = mu if mu is not None else rows * cols / (4.0 * abs_sum + 1e-12)
    if lam_v <= 0 or mu_v <= 0:
        raise ValueError("lam and mu must be positive")

    low_rank = torch.zeros_like(w)
    sparse = torch.zeros_like(w)
    dual = torch.zeros_like(w)
    norm_w = float(torch.linalg.norm(w)) + 1e-12

    residual_norm = float("inf")
    iteration = 0
    for iteration in range(1, max_iter + 1):
        u, sigma, vt = torch.linalg.svd(w - sparse + dual / mu_v, full_matrices=False)
        sigma_shrunk = torch.clamp(sigma - 1.0 / mu_v, min=0.0)
        with _fp32_products(w):
            low_rank = (u * sigma_shrunk) @ vt
        residual_in = w - low_rank + dual / mu_v
        sparse = torch.sign(residual_in) * torch.clamp(
            torch.abs(residual_in) - lam_v / mu_v, min=0.0
        )
        residual = w - low_rank - sparse
        dual = dual + mu_v * residual
        residual_norm = float(torch.linalg.norm(residual) / norm_w)
        if residual_norm <= tol:
            break
    return RPCAResult(
        low_rank=low_rank.detach().cpu().numpy().astype(np.float64),
        sparse=sparse.detach().cpu().numpy().astype(np.float64),
        decomposition_eps=np.finfo(np.float32).eps,
        iterations=iteration,
        residual_norm=residual_norm,
    )


def _candidate_table(
    rpca: RPCAResult,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return rpca.table


def _candidate_kind(kind_code: int) -> CAPCandidateKind:
    return CAPCandidateKind.RANK if int(kind_code) == 0 else CAPCandidateKind.SPARSE


def _candidate_id(layer: str, kind: CAPCandidateKind, local_index: int) -> str:
    return f"{layer}:{kind.value}:{local_index}"


def _candidates_for_rpca(layer: str, rpca: RPCAResult) -> tuple[CAPCandidate, ...]:
    kinds, indices, values, costs, _ = _candidate_table(rpca)
    rows, cols = rpca.low_rank.shape
    candidates: list[CAPCandidate] = []
    for kind_code, local_index, value, cost in zip(kinds, indices, values, costs):
        kind = _candidate_kind(int(kind_code))
        index = int(local_index)
        candidates.append(
            CAPCandidate(
                id=_candidate_id(layer, kind, index),
                layer=layer,
                kind=kind,
                local_index=index,
                value=float(value),
                cost=int(cost),
                shape=(int(rows), int(cols)),
            )
        )
    return tuple(candidates)


def build_cap_candidate_pool(
    matrices: Mapping[str, np.ndarray],
    *,
    lam: float | None = None,
    max_iter: int = 200,
    backend: str = "numpy",
    device: object | None = None,
) -> CAPCandidatePool:
    """Run CAP Stage 1 and expose rank/sparse candidates for Stage 2."""

    if not matrices:
        raise ValueError("matrices must not be empty")
    decompositions = {
        name: robust_pca(
            np.asarray(matrix, dtype=np.float64),
            lam=lam,
            max_iter=max_iter,
            backend=backend,
            device=device,
        )
        for name, matrix in matrices.items()
    }
    candidates: list[CAPCandidate] = []
    for name, rpca in decompositions.items():
        candidates.extend(_candidates_for_rpca(name, rpca))
    return CAPCandidatePool(decompositions=decompositions, candidates=tuple(candidates))


def _candidate_sort_key(candidate: CAPCandidate, score: float) -> tuple[float, str, int, int]:
    kind_rank = 0 if candidate.kind is CAPCandidateKind.RANK else 1
    return (-float(score), candidate.layer, kind_rank, int(candidate.local_index))


def select_cap_candidates(
    candidates: tuple[CAPCandidate, ...] | list[CAPCandidate],
    *,
    scores: Mapping[str, float] | None = None,
    budget: int,
) -> tuple[CAPCandidate, ...]:
    """Select candidates deterministically under a hard parameter budget."""

    if budget < 0:
        raise ValueError("budget must be non-negative")
    score_map = scores or {
        candidate.id: candidate.value / max(float(candidate.cost), 1.0) for candidate in candidates
    }
    selected: list[CAPCandidate] = []
    used = 0
    for candidate in sorted(
        candidates, key=lambda item: _candidate_sort_key(item, score_map.get(item.id, 0.0))
    ):
        if used + candidate.cost > budget:
            continue
        selected.append(candidate)
        used += candidate.cost
    return tuple(selected)


def _selection_from_candidates(
    candidates: tuple[CAPCandidate, ...], selected: tuple[CAPCandidate, ...]
) -> np.ndarray:
    selected_ids = {candidate.id for candidate in selected}
    return np.asarray([candidate.id in selected_ids for candidate in candidates], dtype=bool)


def _compression_from_selection(rpca: RPCAResult, selection: np.ndarray) -> CAPCompression:
    u, sigma, vt = rpca.svd
    kinds, indices, _, costs, _ = rpca.table
    if len(selection) != len(costs):
        raise ValueError("selection must match the candidate pool")
    rank_mask = np.zeros_like(sigma, dtype=bool)
    sparse_mask_flat = np.zeros(rpca.sparse.size, dtype=bool)
    rank_mask[indices[(kinds == 0) & selection]] = True
    sparse_mask_flat[indices[(kinds == 1) & selection]] = True
    # Eqs. 15-17 absorb sqrt(sigma) into each of the two factors.
    root = np.sqrt(sigma[rank_mask])
    left = u[:, rank_mask] * root
    right = root[:, None] * vt[rank_mask, :]
    low_rank = left @ right
    sparse_mask = sparse_mask_flat.reshape(rpca.sparse.shape)
    sparse = rpca.sparse * sparse_mask
    return CAPCompression(
        low_rank=low_rank,
        sparse=sparse,
        rank_mask=rank_mask,
        sparse_mask=sparse_mask,
        parameter_count=int(np.sum(costs * selection)),
        factors=(left, right),
    )


def _relative_error(matrix: np.ndarray, compression: CAPCompression) -> float:
    denom = np.linalg.norm(matrix, ord="fro") + 1e-12
    return float(np.linalg.norm(matrix - compression.reconstructed, ord="fro") / denom)


def compress_global_rank_sparsity(
    matrix: np.ndarray,
    *,
    budget: int,
    lam: float | None = None,
    max_iter: int = 200,
) -> CAPCompression:
    """Compress one matrix using RPCA candidates and global score selection."""

    if budget <= 0:
        raise ValueError("budget must be positive")
    pool = build_cap_candidate_pool({"matrix": matrix}, lam=lam, max_iter=max_iter)
    rpca = pool.decompositions["matrix"]
    if not pool.candidates:
        return _compression_from_selection(rpca, np.zeros(0, dtype=bool))

    selected = select_cap_candidates(pool.candidates, budget=budget)
    selection = _selection_from_candidates(pool.candidates, selected)
    return _compression_from_selection(rpca, selection)


def optimize_global_rank_sparsity(
    matrix: np.ndarray,
    *,
    budget: int,
    lam: float | None = None,
    max_iter: int = 200,
    policy_steps: int = 120,
    samples_per_step: int = 8,
    learning_rate: float = 0.1,
    seed: int | None = None,
) -> CAPSearchResult:
    """Run the same probability updates for a single reconstruction objective."""
    result = optimize_global_rank_sparsity_for_matrices(
        {"matrix": matrix},
        total_budget=budget,
        lam=lam,
        max_iter=max_iter,
        policy_steps=policy_steps,
        samples_per_step=samples_per_step,
        learning_rate=learning_rate,
        seed=seed,
    )
    history = tuple(
        CAPPolicyStep(row.step, -row.loss, row.loss, row.parameter_count) for row in result.history
    )
    return CAPSearchResult(result.compressions["matrix"], -result.final_loss, history)


@dataclass(frozen=True)
class CAPGlobalPolicyStep:
    step: int
    loss: float
    parameter_count: float
    expected_parameters: float
    baseline: float


@dataclass(frozen=True)
class CAPGlobalSearchResult:
    compressions: dict[str, CAPCompression]
    parameter_count: int
    final_loss: float
    history: tuple[CAPGlobalPolicyStep, ...]
    probabilities: dict[str, np.ndarray]

    @property
    def selected_count(self) -> int:
        return sum(
            int(np.count_nonzero(c.rank_mask) + np.count_nonzero(c.sparse_mask))
            for c in self.compressions.values()
        )

    @property
    def selected_candidates(self) -> tuple[CAPCandidate, ...]:
        """Materialize detailed metadata only for callers requesting it."""
        rows = []
        for name, comp in self.compressions.items():
            shape = comp.sparse.shape
            indices = np.flatnonzero(comp.rank_mask)
            if len(indices):
                left, right = comp.factors
                singular = np.linalg.norm(left, axis=0) * np.linalg.norm(right, axis=1)
                for index, value in zip(indices, singular, strict=True):
                    kind = CAPCandidateKind.RANK
                    rows.append(
                        CAPCandidate(
                            _candidate_id(name, kind, int(index)),
                            name,
                            kind,
                            int(index),
                            float(value),
                            sum(shape),
                            shape,
                        )
                    )
            for index in np.flatnonzero(comp.sparse_mask):
                kind = CAPCandidateKind.SPARSE
                rows.append(
                    CAPCandidate(
                        _candidate_id(name, kind, int(index)),
                        name,
                        kind,
                        int(index),
                        abs(float(comp.sparse.flat[index])),
                        1,
                        shape,
                    )
                )
        return tuple(rows)

    @property
    def best_loss(self):
        """Compatibility name. This is the loss of the deterministic deployment mask."""
        return self.final_loss


def _compressions_from_global_selection(
    rpcas: dict[str, RPCAResult],
    offsets: dict[str, tuple[int, int]],
    selection: np.ndarray,
) -> dict[str, CAPCompression]:
    return {
        name: _compression_from_selection(rpca, selection[start:end])
        for name, rpca in rpcas.items()
        for start, end in [offsets[name]]
    }


def _global_default_loss(
    matrices: dict[str, np.ndarray], compressions: dict[str, CAPCompression]
) -> float:
    return float(
        np.mean(
            [
                _relative_error(matrices[name], compression)
                for name, compression in compressions.items()
            ]
        )
    )


def _project_probabilities(probs: np.ndarray, costs: np.ndarray, budget: int) -> np.ndarray:
    """Euclidean projection onto [0,1]^n with costs @ p <= K (Eq. 9).

    KKT gives p_i = clip(z_i - multiplier * cost_i, 0, 1). Take the
    feasible side of the bisection bracket, including at floating-point ties.
    """
    if not np.isfinite(probs).all():
        raise FloatingPointError("nonfinite policy update")
    clipped = np.clip(probs, 0.0, 1.0)
    if costs @ clipped <= budget:
        return clipped
    lo, hi = 0.0, float(np.max(probs / costs))
    for _ in range(64):
        mid = (lo + hi) * 0.5
        if mid == lo or mid == hi:
            break
        if costs @ np.clip(probs - mid * costs, 0.0, 1.0) > budget:
            lo = mid
        else:
            hi = mid
    return np.clip(probs - hi * costs, 0.0, 1.0)


def _select_by_probabilities(probs: np.ndarray, costs: np.ndarray, budget: int) -> np.ndarray:
    selection = np.zeros(len(probs), dtype=bool)
    used = 0
    # Take the entire affordable prefix in one operation. After the
    # first overflow only a small residual budget can remain.
    order = np.argsort(-probs, kind="stable")
    cumulative = np.cumsum(costs[order], dtype=np.int64)
    end = int(np.searchsorted(cumulative, budget, side="right"))
    selection[order[:end]] = True
    if end:
        used = int(cumulative[end - 1])
    for index in order[end:]:
        if used == budget:
            break
        cost = int(costs[index])
        if used + cost > budget:
            continue
        selection[index] = True
        used += cost
    return selection


def optimize_global_rank_sparsity_for_matrices(
    matrices: dict[str, np.ndarray],
    *,
    total_budget: int,
    evaluator: Callable[[dict[str, CAPCompression]], float] | None = None,
    lam: float | None = None,
    max_iter: int = 200,
    policy_steps: int = 120,
    samples_per_step: int = 8,
    learning_rate: float = 0.1,
    beta: float = 0.9,
    epsilon: float = 1e-8,
    seed: int | None = None,
    backend: str = "numpy",
    device: object | None = None,
) -> CAPGlobalSearchResult:
    """CAP Stage 2 global Bernoulli allocation across multiple matrices.

    ``evaluator`` receives a mapping from layer name to CAPCompression and returns
    a calibration loss. If omitted, the optimizer uses average reconstruction error.
    """

    if not matrices:
        raise ValueError("matrices must not be empty")
    if total_budget <= 0:
        raise ValueError("total_budget must be positive")
    if policy_steps <= 0 or samples_per_step <= 0:
        raise ValueError("policy_steps and samples_per_step must be positive")
    if (
        not np.isfinite([beta, epsilon, learning_rate]).all()
        or not 0 < beta < 1
        or epsilon <= 0
        or learning_rate <= 0
    ):
        raise ValueError("require finite positive learning_rate and epsilon and beta in (0,1)")

    matrix_arrays = {
        name: np.asarray(matrix, dtype=np.float64) for name, matrix in matrices.items()
    }
    # Use a canonical order for tied probabilities. Do not allocate a
    # Python candidate object for every nonzero weight during training.
    rpcas = {
        name: robust_pca(
            matrix_arrays[name], lam=lam, max_iter=max_iter, backend=backend, device=device
        )
        for name in sorted(matrix_arrays)
    }
    offsets = {}
    cursor = 0
    for name, rpca in rpcas.items():
        start = cursor
        cursor += len(rpca.table[3])
        offsets[name] = (start, cursor)

    def score_fn(comps: dict[str, CAPCompression]) -> float:
        value = (
            float(evaluator(comps))
            if evaluator is not None
            else _global_default_loss(matrix_arrays, comps)
        )
        if not np.isfinite(value):
            raise ValueError("calibration loss must be finite")
        return value

    costs = np.concatenate([rpca.table[3] for rpca in rpcas.values()]).astype(np.float64)
    rng = np.random.default_rng(seed)
    probs = np.full(cursor, min(0.5, total_budget / max(float(costs.sum()), 1.0)))

    def measure(mask):
        return score_fn(_compressions_from_global_selection(rpcas, offsets, mask))

    history = []
    if cursor:
        # A separate draw initializes the EMA on the scale of the task loss.
        baseline = measure(rng.random(cursor) < probs)
        for step in range(1, policy_steps + 1):
            grad = np.zeros_like(probs)
            losses = []
            sampled_costs = []
            denominator = probs * (1.0 - probs) + epsilon
            for _ in range(samples_per_step):
                mask = rng.random(cursor) < probs
                loss = measure(mask)
                # Eqs. 11-13. Update the baseline on each loss, then
                # average the score-function estimates at the same policy.
                baseline = beta * baseline + (1.0 - beta) * loss
                grad += (loss - baseline) * (mask.astype(float) - probs) / denominator
                losses.append(loss)
                sampled_costs.append(costs @ mask)
            probs = _project_probabilities(
                probs - learning_rate * grad / samples_per_step, costs, total_budget
            )
            history.append(
                CAPGlobalPolicyStep(
                    step,
                    float(np.mean(losses)),
                    float(np.mean(sampled_costs)),
                    float(costs @ probs),
                    float(baseline),
                )
            )

    # Eq. 14 ranks by learned probability itself. No sample is eligible
    # to replace this deterministic mask, even if it had a lower loss.
    selection = _select_by_probabilities(probs, costs, total_budget)
    final = _compressions_from_global_selection(rpcas, offsets, selection)
    probabilities = {name: probs[start:end] for name, (start, end) in offsets.items()}
    return CAPGlobalSearchResult(
        final, int(costs @ selection), score_fn(final), tuple(history), probabilities
    )
