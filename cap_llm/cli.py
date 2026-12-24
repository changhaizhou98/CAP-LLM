from __future__ import annotations

import argparse
import json
from pathlib import Path

from cap_llm.workflow import cap_compress


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cap-llm",
        description="Global low-rank and sparse allocation for language model compression.",
    )
    parser.add_argument(
        "--model-id", required=True, help="Hugging Face model id or local model path."
    )
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--target-roles", default="modern")
    parser.add_argument(
        "--pruner-targets",
        default=None,
        help="Text, JSON, JSONL, or Torch state file with pruned target names.",
    )
    parser.add_argument(
        "--calibration-data",
        default=None,
        help="Plain text or JSONL file for calibration loss batches.",
    )
    parser.add_argument("--calibration-text-field", default="text")
    parser.add_argument("--calibration-max-samples", type=int, default=8)
    parser.add_argument("--calibration-max-length", type=int, default=128)
    parser.add_argument("--calibration-batch-size", type=int, default=1)
    parser.add_argument("--budget", type=int, required=True, help="Total CAP parameter budget.")
    parser.add_argument("--max-iter", type=int, default=20)
    parser.add_argument("--policy-steps", type=int, default=4)
    parser.add_argument("--samples-per-step", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--rpca-lambda", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--device",
        default=None,
        help="Target device: cpu, cuda[:N], or npu[:N]. Auto-detects when omitted.",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        help="Compute dtype: float32, float16, bfloat16, or auto. Device-aware default when omitted.",
    )
    parser.add_argument(
        "--rpca-backend",
        default="numpy",
        choices=["numpy", "torch"],
        help="CAP Stage 1 RPCA backend. 'torch' runs SVD on the device.",
    )
    parser.add_argument(
        "--output", default=None, help="Optional run directory. Writes summary.json when supplied."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = cap_compress(
        model_id=args.model_id,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
        revision=args.revision,
        budget=args.budget,
        pruner_targets=args.pruner_targets,
        calibration_data=args.calibration_data,
        calibration_text_field=args.calibration_text_field,
        calibration_max_samples=args.calibration_max_samples,
        calibration_max_length=args.calibration_max_length,
        calibration_batch_size=args.calibration_batch_size,
        target_roles=args.target_roles,
        max_iter=args.max_iter,
        policy_steps=args.policy_steps,
        samples_per_step=args.samples_per_step,
        learning_rate=args.learning_rate,
        beta=args.beta,
        lam=args.rpca_lambda,
        seed=args.seed,
        device=args.device,
        dtype=args.dtype,
        rpca_backend=args.rpca_backend,
    )

    if args.output:
        result.save(Path(args.output))
    print(json.dumps(result.summary, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
