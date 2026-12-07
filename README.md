# Tangent Replay

Tangent Replay compiles banks of donor interventions for parallel-residual language models. It skips attention calls and MLP rows that cannot affect the requested final-token readout. The repository includes compiler implementations, benchmark drivers for Pythia and Phi-2, and scripts for auditing saved runs.

## Repository map

| Directory | Contents |
| --- | --- |
| [src/tangent_replay](src/tangent_replay) | Compiler and execution code |
| [experiments](experiments) | Pythia and Phi-2 benchmark drivers |
| [analyses](analyses) | Qualification and saved-result audits |
| [tests](tests) | Compiler, protocol, and compatibility tests |

## Install and test

The benchmark environment uses Python 3.12 and Transformers 4.46.3. The Phi-2 NNsight baseline uses NNsight 0.5.15.

```sh
uv venv --python 3.12
uv pip install -e ".[test]" "transformers==4.46.3"
uv run --no-sync python -m pytest tests/test_tangent_replay_imports.py tests/test_pythia_compiler_v1.py
```

Install NNsight alongside the Transformers pin to run its comparison:

```sh
uv pip install "transformers==4.46.3" "nnsight==0.5.15"
```

For GPU benchmark replication, use PyTorch 2.6.0 with CUDA 12.4 and the relevant model checkpoint and task assignments. See the driver options before launching a run.

```sh
uv run --no-sync python -m experiments.pythia_compiler_study.run --help
uv run --no-sync python -m experiments.phi_compiler_study --help
uv run --no-sync python -m analyses.phi2_independent_audit --help
```

## Compatibility

Use `tangent_replay` in new code. Existing `routing_aware_atos` imports resolve to the same modules through a compatibility shim. The earlier activation-transport scripts also remain available. Their `real-model` extra targets a newer Transformers version and belongs in a separate environment.
