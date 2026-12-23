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
  --budget 2000000 --policy-steps 4 --samples-per-step 2 --output runs/cap
```

The CLI stores the summary in `summary.json`. The Python API returns the compressed model as well.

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

The implementation uses ADMM for robust PCA and searches a finite candidate pool. Intermediate Bernoulli samples can exceed the budget and receive a penalty. Only feasible selections are eligible for the final result. Selected factors are retained directly to avoid introducing spurious directions through roundoff.

The NumPy decomposition uses float64. The optional Torch backend uses float32. Candidate construction, dense SVD and repeated model evaluation can be expensive. This is a reference implementation for method experiments. It does not implement the paper's optimized serving system or claim hardware speedups.

## Provenance

The history before the standalone package tracks the method files and shared helpers from [TIDAL at `9862c8a`](https://github.com/changhaizhou98/tidal-ai/tree/9862c8a34197972ebc11b5e29feda035bfee7d9e). Filtering by path preserves authors and dates and changes commit IDs. The [source map](HISTORY.md) links each imported revision to its original commit.
