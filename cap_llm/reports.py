from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

from cap_llm.layers import CAPRunResult

__all__ = ["save_summary_json", "summarize_cap_run"]


def _jsonable_target_roles(target_roles: object | None) -> object | None:
    if target_roles is None or isinstance(target_roles, (str, int, float, bool)):
        return target_roles
    if isinstance(target_roles, Mapping):
        return {str(key): str(value) for key, value in target_roles.items()}
    if isinstance(target_roles, Iterable):
        return [getattr(role, "value", str(role)) for role in target_roles]
    return str(target_roles)


def save_summary_json(summary: dict[str, object], output_dir: str | Path) -> Path:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "summary.json"
    path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return path


def summarize_cap_run(
    result: CAPRunResult,
    *,
    model_id: str,
    target_roles: object | None = None,
    pruner_target_count: int | None = None,
    calibration_batches: int | None = None,
    max_layers: int | None = None,
) -> dict[str, object]:
    summary: dict[str, object] = {
        "method": "cap",
        "model_id": model_id,
        "target_roles": _jsonable_target_roles(target_roles),
        "target_count": len(result.targets),
        "compressed_layers": len(result.layer_summaries),
        "parameter_count": result.global_result.parameter_count,
        "budget_scope": "low-rank factors plus sparse values, excluding indices and bias",
        "selected_candidates": result.global_result.selected_count,
        "final_loss": result.global_result.final_loss,
        "best_loss": result.global_result.final_loss,
        "layers": [layer.__dict__ for layer in result.layer_summaries[:max_layers]],
    }
    if pruner_target_count is not None:
        summary["pruner_target_count"] = int(pruner_target_count)
    if calibration_batches is not None:
        summary["calibration_batches"] = int(calibration_batches)
    return summary
