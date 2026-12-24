# CAP

Compress several weight matrices under a single parameter budget. Robust PCA splits each weight matrix into low-rank and sparse components. A Bernoulli policy allocates the budget across singular directions and individual residual entries.

[Paper · ICLR 2026](https://openreview.net/forum?id=ZaPmQ0NHs4) · [Method source](cap_llm/core.py) · [Origin in TIDAL](https://github.com/changhaizhou98/tidal-ai/tree/9862c8a34197972ebc11b5e29feda035bfee7d9e/tidal/methods/global_rank_sparsity) · [BibTeX](citation.bib)

This repository provides a standalone reference implementation derived from TIDAL. It contains no original experiment logs, checkpoints or benchmark outputs. The example runs a new CPU experiment on synthetic inputs. Its scores describe that example only.

## Run the example

Use Python 3.10 or newer in a fresh environment. After installation the example runs offline.

```bash
git clone https://github.com/changhaizhou98/CAP-LLM.git
cd CAP-LLM
python -m pip install -e ".[hf,test]"
python examples/compress.py
python -m pytest -q
```

The [example](examples/compress.py) creates a network with known low-rank and sparse structure. It selects components using output mean squared error on calibration inputs and evaluates the final model on separate inputs. It prints both the retained value count and actual tensor bytes, including sparse indices.

## Compress a model

Start with a few linear maps. Set `MODEL_DIR` to a local Hugging Face causal language model. Supply one module name per line in `targets.txt` and one calibration text per line in `calibration.txt`.

```bash
python -m cap_llm --model-id "$MODEL_DIR" --local-files-only \
  --pruner-targets targets.txt --calibration-data calibration.txt \
  --budget 2000000 --policy-steps 80 --samples-per-step 8 --output runs/cap
```

The CLI stores the summary in `summary.json`. The Python API returns the compressed model as well. These are example budgets. For larger calibration runs, choose `--calibration-max-samples`, `--policy-steps`, `--samples-per-step` and `--learning-rate` for the task and loss scale.

```python
from cap_llm.layers import run_cap_compression


def compress(model, targets, batches, loss_fn, budget):
    return run_cap_compression(
        model,
        name_filter=set(targets).__contains__,
        total_budget=budget,
        calibration_batches=batches,
        loss_fn=loss_fn,
        max_iter=80,
        policy_steps=12,
        samples_per_step=6,
        seed=11,
    )
```

The callback receives the candidate model and one batch. Lower losses are better. The built-in causal language model objective weights batches by the number of valid next-token labels. A custom objective is averaged over batches. With no calibration data or evaluator, the optimizer minimizes mean relative Frobenius reconstruction error.

## Implementation scope

A rank-one direction of an `m × n` matrix costs `m + n` values. Each sparse entry costs one value. Sparse indices and bias occupy additional storage. The report separates the selected value count from bytes in the factors, sparse coordinates and residual values. Smaller parameter counts need not reduce memory or latency.

[The ICLR paper](https://arxiv.org/pdf/2505.03801v3) specifies two stages.

1. **RPCA, Eqs. 3–8.** ADMM alternates singular value thresholding and elementwise soft thresholding, then updates the dual variable. The default `λ` is `1 / sqrt(max(m, n))`. Use `--rpca-lambda` to change it.
2. **Global selection, Eqs. 9–17.** Give each nonzero singular direction and residual entry a Bernoulli probability. Initialize all probabilities to the smaller of 0.5 and the budget divided by total candidate cost. Use an independent pilot mask to initialize the loss baseline. For every sample update the exponential moving average (`--beta` defaults to 0.9), then use the centered loss to estimate the gradient with respect to probabilities. Average gradients across the mask batch. Project onto the box and the cost-weighted expected budget after every update. A stochastic mask can cost more than the budget. Its loss is the unmodified calibration loss.

The final mask uses descending learned probability across all matrices. It skips candidates that no longer fit. Ties use layer name, rank before sparse entry, then local index. This can leave unused capacity when no remaining candidate fits. Split each retained singular value equally between its two factors using its square root. The final loss is evaluated on this deterministic mask. `best_loss` is retained as a compatibility alias for `final_loss`. The former overflow penalty and best-random-mask fallback have been removed.

`result.global_result.history` contains mean sampled loss, mean sampled cost, projected expected cost and the EMA baseline for each step. `probabilities` stores each layer's probabilities in the order of its nonzero singular values followed by nonzero sparse entries in row-major order. The low-level `compress_global_rank_sparsity` helper is a magnitude-based allocation utility. Use `run_cap_compression` with calibration batches for learned pruning.

The NumPy decomposition uses float64. The optional Torch backend uses float32. For CUDA FP32 matrix products the reference path temporarily requests the highest matmul precision and restores the previous setting. Because PyTorch exposes this setting process-wide, run calibration separately from concurrent workloads that modify it. Candidate construction, dense SVD and repeated model evaluation can be expensive. This is a reference implementation for method experiments. It does not implement the paper's optimized serving system or claim hardware speedups.

## Provenance

The history before the standalone package tracks the method files and shared helpers from [TIDAL at `9862c8a`](https://github.com/changhaizhou98/tidal-ai/tree/9862c8a34197972ebc11b5e29feda035bfee7d9e). Filtering by path preserves authors and dates and changes commit IDs. The [source map](HISTORY.md) links each imported revision to its original commit.
