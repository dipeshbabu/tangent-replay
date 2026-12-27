# Tangent Replay

Tangent Replay compiles banks of donor interventions for parallel-residual language models. It skips attention calls and MLP rows that cannot affect the requested final-token readout. The repository includes compiler implementations, benchmark drivers for Pythia and Phi-2, and scripts for auditing saved runs.

## Repository map

| Directory | Contents |
| --- | --- |
| [src/tangent_replay](src/tangent_replay) | Compiler and execution code |
| [experiments](experiments) | Pythia and Phi-2 benchmark drivers |
| [analyses](analyses) | Qualification and saved-result audits |
| [configs](configs) | Benchmark model configuration |
| [tests](tests) | Compiler and protocol tests |

## Install and test

The benchmark environment uses Python 3.12 and Transformers 4.46.3. The Phi-2 NNsight baseline uses NNsight 0.5.15.

```sh
uv venv --python 3.12
uv pip install -e ".[test]"
uv run --no-sync python -m pytest tests/test_pythia_compiler_v1.py tests/test_pythia_study_statistics_v1.py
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

## Discovery-allocation pilot

This exploratory study asks whether a 90-second Phi-2 search does better with more masks or with more discovery prompts. It uses only the public IOI training split. Later studies must pass its assignment as an excluded input. It also times batched NNsight, checks whether batching changes the chosen circuit, and counts how much attention Replay really skips.

Download the pinned data and model, assign prompts, then run one group on an RTX 3090 before the rest. Finished groups are kept, so repeating the study command without `--groups` resumes the run. The first 10 of the 20 groups cover every template once.

```sh
uv pip install "huggingface_hub[cli]"
huggingface-cli download mib-bench/ioi train.json --repo-type dataset --revision e5f3468f3af4c0883be35cd3bced8c711c95d286 --local-dir artifacts/ioi
mkdir -p artifacts/finite_change/circuit_completion/resources
cp artifacts/ioi/train.json artifacts/finite_change/circuit_completion/resources/ioi_train.json
huggingface-cli download microsoft/phi-2 --revision 810d367871c1d460086d9f82db8696f2e0a0fcd0 --local-dir artifacts/phi-2

uv run --no-sync python -m experiments.phi2_allocation_pilot_protocol artifacts/phi-2/tokenizer.json artifacts/allocation-inputs.json
uv run --no-sync python -m experiments.phi2_allocation_pilot_study --model artifacts/phi-2 --inputs artifacts/allocation-inputs.json --output artifacts/allocation-pilot --groups 1
uv run --no-sync python -m analyses.phi2_allocation_pilot_summary artifacts/allocation-pilot
```
