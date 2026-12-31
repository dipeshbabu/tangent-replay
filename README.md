# Tangent Replay

Tangent Replay evaluates many causal interventions on a transformer. A candidate mask keeps some attention heads and MLPs and replaces the others with cached activations from an aligned donor prompt. The compiler determines which computations can affect the requested output, shares work across masks, and packs the remaining token rows into fixed shapes.

The implementation supports parallel and sequential residual blocks. The dependency analysis preserves the requested output in real arithmetic. In floating-point execution, changes in batching can reorder candidates, so the benchmarks check numerical agreement, rankings and held-out effects separately.

## Check the measurements

The [benchmark data](data/benchmarks/) include timings, memory use, ranking comparisons and all 384 held-out ARC report attempts. The [data guide](data/benchmarks/README.md) describes the units, controls and time budgets. With Python 3.11 or later, run this from the repository root. It requires no third-party packages, model downloads or GPU.

```sh
python analyses/check_benchmarks.py
```

This recomputes report matches, counts within budget and matching reports per hour for both models and all eight implementations. The denominator includes time spent on misses. These summaries can be checked independently of the original inference runs.

## Try the compiler

Install the package and test dependencies in a fresh environment. The original Pythia and Phi-2 experiments use Transformers 4.46.3. We use Python 3.12 and PyTorch 2.6.0 for the CPU checks.

```sh
python -m pip install -e ".[test]" "torch==2.6.0"
python -m pytest -q
python -m analyses.check_oracle
python -m analyses.check_blocks
```

The [reference compiler](src/tangent_replay/intervention_plan.py) works on a small directed acyclic graph. In this example the second mask replaces the doubling operation with its donor value. The final addition still uses the recipient input.

```python
from tangent_replay.intervention_plan import Node, compile_bank

nodes = {
    "double": Node(("x",), lambda x: 2 * x, site="m"),
    "output": Node(("double", "x"), lambda a, b: a + b),
}
plan = compile_bank(
    nodes, sources={"x"}, changed={"x"},
    masks=[{"m"}, set(), {"m"}], readouts=["output"],
)
assert plan.execute(donor={"x": 2}, recipient={"x": 5}) == [(15,), (9,), (15,)]
```

The two identical masks share work. Results retain the original candidate order.

## Find an experiment

| Question | Code |
| --- | --- |
| How does the compiler execute Pythia masks? | [Compiler and graph operators](src/tangent_replay/), [study drivers](experiments/pythia_compiler_study/) |
| How does Phi-2 compare with NNsight? | [Fixed-work search](experiments/phi_compiler_study.py), [deadlines](experiments/phi2_time_fidelity_study.py), [reranking](experiments/phi2_selection_rerank_study.py) |
| How do ARC fidelity, prefix reuse and row packing change? | [ARC Challenge](experiments/phi2_arc_study.py), [paired ablations](experiments/phi2_prefix_packing_study.py) |
| Which schedules work across transformer layouts? | [Architecture and allocation tests](benchmarks/transfer/), [ranking and scheduling](benchmarks/ranking/) |
| How do the selected components affect predictions? | [Ablation and restoration](benchmarks/components/), [held-out report checks](benchmarks/reports/) |
| How are the results verified? | [Audit utilities](analyses/), [regression tests](tests/) |

The [benchmark guide](benchmarks/README.md) covers the separate Transformers 4.57.3 environment and CPU tests for the newer models. The NNsight comparisons use version 0.5.15. GPU experiments require compatible CUDA hardware, model files and task inputs. The release contains source code and sanitized measurements. Obtain model weights and datasets from their respective providers.
