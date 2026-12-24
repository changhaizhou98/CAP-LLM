from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cap_llm.core import (
    CAPCompression,
    CAPGlobalSearchResult,
    _fp32_products,
    compress_global_rank_sparsity,
    optimize_global_rank_sparsity,
    optimize_global_rank_sparsity_for_matrices,
)
from cap_llm.model_support import (
    canonicalize_module_name,
    classify_linear_module_name,
    compose_name_filter,
)

__all__ = [
    "CAPLayerResult",
    "CAPPackedLinear",
    "CAPRunResult",
    "CAPTarget",
    "apply_cap_compression",
    "apply_global_cap_compression",
    "build_cap_calibration_evaluator",
    "collect_cap_targets",
    "run_cap_compression",
    "summarize_cap_layers",
]


@dataclass(frozen=True)
class CAPLayerResult:
    name: str
    parameter_count: int
    rank: int
    sparse_entries: int


@dataclass(frozen=True)
class CAPTarget:
    name: str
    module: nn.Linear
    canonical_name: str
    role: object
    in_features: int
    out_features: int
    parameter_count: int

    def identity_compression(self) -> CAPCompression:
        weight = self.module.weight.detach().cpu().to(torch.float32).numpy()
        return CAPCompression(
            low_rank=weight,
            sparse=np.zeros_like(weight),
            rank_mask=np.ones(min(weight.shape), dtype=bool),
            sparse_mask=np.zeros_like(weight, dtype=bool),
            parameter_count=int(weight.size),
        )


@dataclass(frozen=True)
class CAPRunResult:
    compressed_model: nn.Module
    targets: tuple[CAPTarget, ...]
    global_result: CAPGlobalSearchResult
    layer_summaries: tuple[CAPLayerResult, ...]


class CAPPackedLinear(nn.Module):
    """Linear layer represented as low-rank factors plus a sparse residual."""

    def __init__(
        self,
        low_rank_left: torch.Tensor,
        low_rank_right: torch.Tensor,
        sparse: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        parameter_count: int,
    ):
        super().__init__()
        if low_rank_left.ndim != 2 or low_rank_right.ndim != 2 or sparse.ndim != 2:
            raise ValueError("CAP tensors must be matrices")
        self.in_features = int(sparse.shape[1])
        self.out_features = int(sparse.shape[0])
        self.parameter_count = int(parameter_count)
        self.rank = int(low_rank_right.shape[0])
        sparse = sparse.to(torch.float32)
        sparse_indices = torch.nonzero(sparse, as_tuple=False).to(torch.long)
        self.sparse_entries = int(sparse_indices.shape[0])
        self.register_buffer("low_rank_left", low_rank_left.to(torch.float32))
        self.register_buffer("low_rank_right", low_rank_right.to(torch.float32))
        self.register_buffer("sparse_indices", sparse_indices)
        self.register_buffer(
            "sparse_values",
            sparse[sparse_indices[:, 0], sparse_indices[:, 1]]
            if self.sparse_entries
            else sparse.new_empty((0,)),
        )
        self.register_buffer("_cached_weight", None)
        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)

    @classmethod
    def from_linear(
        cls,
        module: nn.Linear,
        *,
        budget: int,
        max_iter: int = 200,
        use_policy: bool = True,
        policy_steps: int = 80,
        samples_per_step: int = 8,
        seed: int | None = None,
    ) -> CAPPackedLinear:
        weight = module.weight.detach().cpu().to(torch.float32).numpy()
        if use_policy:
            compression = optimize_global_rank_sparsity(
                weight,
                budget=budget,
                max_iter=max_iter,
                policy_steps=policy_steps,
                samples_per_step=samples_per_step,
                seed=seed,
            ).compression
        else:
            compression = compress_global_rank_sparsity(weight, budget=budget, max_iter=max_iter)
        return cls.from_compression(module, compression)

    @classmethod
    def from_compression(cls, module: nn.Linear, compression: CAPCompression) -> CAPPackedLinear:
        left, right = _factorize_low_rank(compression)
        sparse = torch.from_numpy(compression.sparse).to(
            dtype=torch.float32, device=module.weight.device
        )
        return cls(
            left.to(device=module.weight.device),
            right.to(device=module.weight.device),
            sparse,
            module.bias,
            parameter_count=compression.parameter_count,
        )

    def reconstructed_weight(self) -> torch.Tensor:
        if self.rank == 0:
            low_rank = self.low_rank_left.new_zeros((self.out_features, self.in_features))
        else:
            with _fp32_products(self.low_rank_left):
                low_rank = self.low_rank_left @ self.low_rank_right
        if self.sparse_entries == 0:
            return low_rank
        sparse = low_rank.new_zeros((self.out_features, self.in_features))
        sparse[self.sparse_indices[:, 0], self.sparse_indices[:, 1]] = self.sparse_values.to(
            dtype=low_rank.dtype,
            device=low_rank.device,
        )
        return low_rank + sparse

    @property
    def residual_dtype(self) -> torch.dtype:
        return self.sparse_values.dtype

    @property
    def residual_device(self) -> torch.device:
        return self.sparse_values.device

    def enable_inference_cache(
        self,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        weight = self.reconstructed_weight()
        if dtype is not None or device is not None:
            weight = weight.to(dtype=dtype or weight.dtype, device=device or weight.device)
        self._cached_weight = weight.detach()

    def clear_inference_cache(self) -> None:
        self._cached_weight = None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        with _fp32_products(inputs):
            return self._apply_factors(inputs)

    def _apply_factors(self, inputs: torch.Tensor) -> torch.Tensor:
        bias = (
            self.bias.to(dtype=inputs.dtype, device=inputs.device)
            if self.bias is not None
            else None
        )
        cached_weight = self._cached_weight
        if (
            cached_weight is not None
            and cached_weight.dtype == inputs.dtype
            and cached_weight.device == inputs.device
        ):
            return F.linear(inputs, cached_weight, bias)
        output = None
        if self.rank != 0:
            right = self.low_rank_right.to(dtype=inputs.dtype, device=inputs.device)
            left = self.low_rank_left.to(dtype=inputs.dtype, device=inputs.device)
            output = F.linear(F.linear(inputs, right), left)
        if self.sparse_entries == 0:
            if output is None:
                output_shape = (*inputs.shape[:-1], self.out_features)
                output = inputs.new_zeros(output_shape)
            return output + bias if bias is not None else output
        sparse_indices = self.sparse_indices.to(device=inputs.device)
        # Sparse matrix multiplication avoids building [tokens, nonzeros]
        # intermediates during calibration on long sequences.
        if inputs.device.type in ("cpu", "cuda"):
            dtype = torch.float64 if inputs.dtype == torch.float64 else torch.float32
            sparse = torch.sparse_coo_tensor(
                sparse_indices.T,
                self.sparse_values.to(device=inputs.device, dtype=dtype),
                (self.out_features, self.in_features),
                is_coalesced=True,
            )
            flat = inputs.reshape(-1, self.in_features).to(dtype)
            residual = torch.sparse.mm(sparse, flat.T).T.to(inputs.dtype)
            residual = residual.reshape(*inputs.shape[:-1], self.out_features)
            result = residual if output is None else output + residual
            return result + bias if bias is not None else result
        rows = sparse_indices[:, 0]
        cols = sparse_indices[:, 1]
        values = self.sparse_values.to(dtype=inputs.dtype, device=inputs.device)
        selected = inputs.index_select(-1, cols) * values
        residual = inputs.new_zeros((*inputs.shape[:-1], self.out_features))
        row_index = rows.view(*([1] * (selected.ndim - 1)), -1).expand_as(selected)
        residual.scatter_add_(-1, row_index, selected)
        result = residual if output is None else output + residual
        return result + bias if bias is not None else result


def _factorize_low_rank(compression: CAPCompression) -> tuple[torch.Tensor, torch.Tensor]:
    # Preserve the selected basis. A fresh SVD in float32 may promote tiny
    # roundoff residuals to additional, unbudgeted factors.
    if compression.factors is not None:
        left, right = compression.factors
        return torch.from_numpy(left.astype(np.float32)), torch.from_numpy(right.astype(np.float32))
    low_rank = np.asarray(compression.low_rank, dtype=np.float64)
    if low_rank.size == 0 or not np.any(low_rank):
        rows, cols = low_rank.shape
        return torch.zeros((rows, 0), dtype=torch.float32), torch.zeros(
            (0, cols), dtype=torch.float32
        )
    u, sigma, vt = np.linalg.svd(low_rank, full_matrices=False)
    keep = np.arange(len(sigma)) < int(np.count_nonzero(compression.rank_mask))
    if not np.any(keep):
        rows, cols = low_rank.shape
        return torch.zeros((rows, 0), dtype=torch.float32), torch.zeros(
            (0, cols), dtype=torch.float32
        )
    root = np.sqrt(sigma[keep])
    left = torch.from_numpy((u[:, keep] * root).astype(np.float32))
    right = torch.from_numpy((root[:, None] * vt[keep, :]).astype(np.float32))
    return left, right


def _set_submodule(model: nn.Module, name: str, module: nn.Module) -> None:
    parent = model
    parts = name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], module)


def _get_submodule(model: nn.Module, name: str) -> nn.Module:
    module: nn.Module = model
    for part in name.split("."):
        module = getattr(module, part)
    return module


def collect_cap_targets(
    model: nn.Module,
    *,
    name_filter: Callable[[str], bool] | None = None,
    target_roles: object | None = None,
    exclude_target_roles: object | None = None,
) -> tuple[CAPTarget, ...]:
    selected_name_filter = compose_name_filter(
        name_filter,
        target_roles=target_roles,
        exclude_roles=exclude_target_roles,
    )
    targets: list[CAPTarget] = []
    for name, module in model.named_modules():
        if not name or not isinstance(module, nn.Linear):
            continue
        if selected_name_filter is not None and not selected_name_filter(name):
            continue
        canonical_name = canonicalize_module_name(name)
        targets.append(
            CAPTarget(
                name=name,
                module=module,
                canonical_name=canonical_name,
                role=classify_linear_module_name(canonical_name),
                in_features=int(module.in_features),
                out_features=int(module.out_features),
                parameter_count=int(module.weight.numel()),
            )
        )
    return tuple(targets)


def _patch_modules(model: nn.Module, modules: Mapping[str, nn.Module]) -> dict[str, nn.Module]:
    originals: dict[str, nn.Module] = {}
    for name, module in modules.items():
        originals[name] = _get_submodule(model, name)
        _set_submodule(model, name, module)
    return originals


def build_cap_calibration_evaluator(
    model: nn.Module,
    targets: tuple[CAPTarget, ...] | list[CAPTarget],
    calibration_batches: object,
    loss_fn: Callable[[nn.Module, object], torch.Tensor | float],
) -> Callable[[dict[str, CAPCompression]], float]:
    target_by_name = {target.name: target for target in targets}
    batches = tuple(calibration_batches)
    if not batches:
        raise ValueError("calibration_batches must not be empty")

    def evaluator(compressions: dict[str, CAPCompression]) -> float:
        packed_modules: dict[str, nn.Module] = {}
        for name, compression in compressions.items():
            if name not in target_by_name:
                continue
            packed_modules[name] = CAPPackedLinear.from_compression(
                target_by_name[name].module, compression
            )
        originals = _patch_modules(model, packed_modules)
        modes = [(child, child.training) for child in model.modules()]
        model.eval()
        try:
            losses: list[float] = []
            weights: list[int] = []
            with torch.no_grad():
                for batch in batches:
                    # The built-in language-model loss is a mean over valid
                    # next tokens. Other callbacks define one score per batch.
                    from cap_llm.data import causal_lm_loss

                    weight = 1
                    if loss_fn is causal_lm_loss:
                        weight = int((batch["labels"][..., 1:] != -100).sum().item())
                        if not weight:
                            continue
                    loss = loss_fn(model, batch)
                    loss_value = (
                        float(loss.detach().cpu().item())
                        if isinstance(loss, torch.Tensor)
                        else float(loss)
                    )
                    if not np.isfinite(loss_value):
                        raise ValueError("calibration loss must be finite")
                    losses.append(loss_value)
                    weights.append(weight)
            if not weights:
                raise ValueError("calibration has no valid next tokens")
            return float(np.average(losses, weights=weights))
        finally:
            _patch_modules(model, originals)
            for child, training in modes:
                child.training = training

    return evaluator


def apply_cap_compression(
    model: nn.Module,
    budgets: Mapping[str, int],
    *,
    inplace: bool = False,
    max_iter: int = 200,
    use_policy: bool = True,
    policy_steps: int = 80,
    samples_per_step: int = 8,
    seed: int | None = None,
) -> nn.Module:
    target = model if inplace else deepcopy(model)
    modules = dict(target.named_modules())
    missing = sorted(set(budgets) - set(modules))
    if missing:
        raise ValueError(f"unknown linear layers in budgets: {', '.join(missing)}")
    for name, budget in budgets.items():
        module = modules[name]
        if not isinstance(module, nn.Linear):
            raise TypeError(f"{name} is not a torch.nn.Linear module")
        packed = CAPPackedLinear.from_linear(
            module,
            budget=int(budget),
            max_iter=max_iter,
            use_policy=use_policy,
            policy_steps=policy_steps,
            samples_per_step=samples_per_step,
            seed=seed,
        )
        _set_submodule(target, name, packed)
    return target


def _pack_global_result(
    target_model: nn.Module,
    modules: Mapping[str, nn.Linear],
    result: CAPGlobalSearchResult,
) -> None:
    for name, compression in result.compressions.items():
        _set_submodule(
            target_model, name, CAPPackedLinear.from_compression(modules[name], compression)
        )


def run_cap_compression(
    model: nn.Module,
    *,
    total_budget: int,
    inplace: bool = False,
    name_filter: Callable[[str], bool] | None = None,
    target_roles: object | None = None,
    exclude_target_roles: object | None = None,
    calibration_batches: object | None = None,
    loss_fn: Callable[[nn.Module, object], torch.Tensor | float] | None = None,
    evaluator: Callable[[dict[str, CAPCompression]], float] | None = None,
    max_iter: int = 200,
    policy_steps: int = 80,
    samples_per_step: int = 8,
    learning_rate: float = 0.1,
    beta: float = 0.9,
    lam: float | None = None,
    seed: int | None = None,
    rpca_backend: str = "numpy",
    rpca_device: object | None = None,
) -> CAPRunResult:
    target = model if inplace else deepcopy(model)
    targets = collect_cap_targets(
        target,
        name_filter=name_filter,
        target_roles=target_roles,
        exclude_target_roles=exclude_target_roles,
    )
    if not targets:
        raise ValueError("model does not contain matching torch.nn.Linear modules")
    modules = {target_info.name: target_info.module for target_info in targets}
    matrices = {
        name: module.weight.detach().cpu().to(torch.float32).numpy()
        for name, module in modules.items()
    }
    score_fn = evaluator
    if score_fn is not None and calibration_batches is not None:
        raise ValueError("supply a calibration evaluator or calibration batches")
    if score_fn is None and calibration_batches is not None:
        if loss_fn is None:
            raise ValueError("loss_fn is required when calibration_batches are supplied")
        score_fn = build_cap_calibration_evaluator(target, targets, calibration_batches, loss_fn)
    result = optimize_global_rank_sparsity_for_matrices(
        matrices,
        total_budget=total_budget,
        evaluator=score_fn,
        learning_rate=learning_rate,
        beta=beta,
        lam=lam,
        max_iter=max_iter,
        policy_steps=policy_steps,
        samples_per_step=samples_per_step,
        seed=seed,
        backend=rpca_backend,
        device=rpca_device,
    )
    _pack_global_result(target, modules, result)
    target._cap_global_result = result
    return CAPRunResult(
        compressed_model=target,
        targets=targets,
        global_result=result,
        layer_summaries=tuple(summarize_cap_layers(target)),
    )


def apply_global_cap_compression(
    model: nn.Module,
    *,
    total_budget: int,
    inplace: bool = False,
    name_filter: Callable[[str], bool] | None = None,
    target_roles: object | None = None,
    exclude_target_roles: object | None = None,
    evaluator: Callable[[dict[str, CAPCompression]], float] | None = None,
    max_iter: int = 200,
    policy_steps: int = 80,
    samples_per_step: int = 8,
    seed: int | None = None,
) -> nn.Module:
    return run_cap_compression(
        model,
        total_budget=total_budget,
        inplace=inplace,
        name_filter=name_filter,
        target_roles=target_roles,
        exclude_target_roles=exclude_target_roles,
        evaluator=evaluator,
        max_iter=max_iter,
        policy_steps=policy_steps,
        samples_per_step=samples_per_step,
        seed=seed,
    ).compressed_model


def summarize_cap_layers(model: nn.Module) -> list[CAPLayerResult]:
    results: list[CAPLayerResult] = []
    for name, module in model.named_modules():
        if isinstance(module, CAPPackedLinear):
            results.append(
                CAPLayerResult(name, module.parameter_count, module.rank, module.sparse_entries)
            )
    return results
