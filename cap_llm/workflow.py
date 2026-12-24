from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from cap_llm.common import (
    build_calibration_batches_from_text,
    load_or_use_causal_lm,
    merge_pruner_filter,
)
from cap_llm.core import CAPCompression
from cap_llm.data import causal_lm_loss
from cap_llm.device import resolve_device, resolve_dtype
from cap_llm.layers import CAPPackedLinear, run_cap_compression
from cap_llm.reports import save_summary_json, summarize_cap_run


@dataclass(frozen=True)
class CompressionResult:
    model: object
    summary: dict[str, object]
    method_result: object

    def save(self, output_dir: str | Path) -> Path:
        return save_summary_json(self.summary, output_dir)


def cap_compress(
    *,
    model: object | None = None,
    model_id: str | None = None,
    tokenizer: object | None = None,
    cache_dir: str | None = None,
    local_files_only: bool = False,
    trust_remote_code: bool = False,
    revision: str | None = None,
    budget: int,
    pruner_targets: str | Path | Sequence[str] | None = None,
    calibration_data: str | Path | Sequence[str] | None = None,
    calibration_text_field: str = "text",
    calibration_max_samples: int = 8,
    calibration_max_length: int = 128,
    calibration_batch_size: int = 1,
    target_roles: object | None = None,
    name_filter: Callable[[str], bool] | None = None,
    evaluator: Callable[[dict[str, CAPCompression]], float] | None = None,
    max_iter: int = 20,
    policy_steps: int = 4,
    samples_per_step: int = 2,
    learning_rate: float = 0.1,
    beta: float = 0.9,
    lam: float | None = None,
    seed: int | None = 0,
    inplace: bool = False,
    device: object | None = None,
    dtype: object | None = None,
    rpca_backend: str = "numpy",
) -> CompressionResult:
    if calibration_data is not None and evaluator is not None:
        raise ValueError("pass either calibration_data or evaluator")
    resolved_device = resolve_device(device)
    resolved_dtype = resolve_dtype(dtype, resolved_device)
    target_model, loaded_model_id, effective_target_roles = load_or_use_causal_lm(
        model=model,
        model_id=model_id,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
        revision=revision,
        target_roles=target_roles,
        device=resolved_device,
        dtype=resolved_dtype,
    )
    pruner_names, effective_filter = merge_pruner_filter(
        pruner_targets=pruner_targets,
        target_roles=effective_target_roles,
        name_filter=name_filter,
    )
    calibration_batches = build_calibration_batches_from_text(
        revision=revision,
        calibration_data=calibration_data,
        calibration_text_field=calibration_text_field,
        calibration_max_samples=calibration_max_samples,
        calibration_max_length=calibration_max_length,
        calibration_batch_size=calibration_batch_size,
        tokenizer=tokenizer,
        model_id=model_id,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
        device=resolved_device,
    )

    method_result = run_cap_compression(
        target_model,
        total_budget=budget,
        inplace=inplace,
        name_filter=effective_filter,
        target_roles=effective_target_roles,
        calibration_batches=calibration_batches,
        loss_fn=causal_lm_loss if calibration_batches is not None else None,
        evaluator=evaluator,
        max_iter=max_iter,
        policy_steps=policy_steps,
        samples_per_step=samples_per_step,
        learning_rate=learning_rate,
        beta=beta,
        lam=lam,
        seed=seed,
        rpca_backend=rpca_backend,
        rpca_device=resolved_device,
    )
    summary = summarize_cap_run(
        method_result,
        model_id=loaded_model_id,
        target_roles=effective_target_roles,
        pruner_target_count=len(pruner_names) if pruner_names is not None else None,
        calibration_batches=len(calibration_batches) if calibration_batches is not None else None,
    )
    summary["loss_source"] = (
        "user_evaluator"
        if evaluator is not None
        else "calibration_next_token_nll"
        if calibration_batches is not None
        else "mean_relative_frobenius_error"
    )
    summary.update(
        parameter_budget=budget,
        policy_steps=policy_steps,
        samples_per_step=samples_per_step,
        learning_rate=learning_rate,
        beta=beta,
        rpca_lambda=lam,
        selection="global_probability_order",
    )
    summary["packed_bytes_excluding_bias"] = sum(
        v.numel() * v.element_size()
        for m in method_result.compressed_model.modules()
        if isinstance(m, CAPPackedLinear)
        for v in (m.low_rank_left, m.low_rank_right, m.sparse_indices, m.sparse_values)
    )
    summary["seed"] = seed
    summary["revision"] = revision
    return CompressionResult(method_result.compressed_model, summary, method_result)
