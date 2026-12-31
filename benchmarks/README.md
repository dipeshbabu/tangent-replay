# Benchmark suites

Each directory contains a standalone experiment. Start commands from the repository root unless a working directory is specified. Each suite has its own local imports and versioned scoring logic. Run the programs as scripts in separate processes.

## Offline checks

Use Python 3.12 in a separate environment from the Pythia and Phi-2 package. The suites in this directory use Transformers 4.57.3.

```sh
python -m pip install numpy==2.4.6
python benchmarks/check_cpu.py
python -m pip install torch==2.6.0 transformers==4.57.3 tokenizers==0.22.2
python benchmarks/check_cpu.py --models
```

The first command group checks the experimental protocols with synthetic token IDs. It covers group separation, method order, shortlist selection, numerical checks, controls and budget accounting. The second adds tiny randomly initialized networks. Both runs use temporary directories and disable GPU access. Synthetic checks give no benchmark timings.

## Entry points

| Suite | Build inputs | Run controller | Audit complete records |
| --- | --- | --- | --- |
| [Transfer](transfer/) | [inputs.py](transfer/bench/inputs.py) | [serial.py](transfer/bench/serial.py) | [verify_campaign.py](transfer/verify_campaign.py) |
| [Ranking](ranking/) | [prepare_inputs.py](ranking/prepare_inputs.py) | [controller.py](ranking/controller.py) | [report.py](ranking/report.py) |
| [Components](components/) | [build_inputs.py](components/build_inputs.py) | [launch.py](components/launch.py) | [report.py](components/report.py) |
| [Reports](reports/) | [make_inputs.py](reports/make_inputs.py) | [release.py](reports/release.py) | [report.py](reports/report.py) |

Transfer compares transformer layouts, batch sizes, execution policies and search budgets. Ranking checks whether rescoring a shortlist recovers the original decision. Components tests removal and restoration against matched random sets. Reports measures the time required to reproduce the two adjusted effects on held-out questions.

## Inputs and execution

The [public CSV files](../data/benchmarks/) support analysis without access to the original prompts. They cannot reconstruct tokenized inputs, per-candidate logits or full GPU records. The retrospective utilities require the corresponding raw records. The input builders for the historical studies also need the earlier assignments used to exclude repeated examples.

- Transfer uses model-specific tokenizer directories and a prior Phi-2 input archive for exclusions. See `python benchmarks/transfer/bench/inputs.py --help`.
- Ranking uses the transfer assignments, pinned ARC training and test splits, the original ARC exclusion list and earlier Phi-2 inputs. Its calibrated policy is included. Refitting it also needs the original timing and allocator records.
- Components adds ARC validation data and the BLiMP agreement vocabulary. Reports excludes the earlier ranking and component groups. The builders read local source data under `artifacts/` and write model-specific JSON files under each suite's `assignments/` directory.
- For a new study, supply your own aligned assignments following the validation rules in each suite. Never use the CPU test fixtures as evaluation data. Keep each model's discovery and held-out inputs disjoint.

Once your own inputs are in place, run `python benchmarks/freeze.py SUITE` with `transfer`, `ranking`, `components` or `reports`. This records the local source, configuration and assignment digests for that run. It refuses to replace an existing manifest. The resulting manifest identifies your run and cannot certify a previous experiment.

The controller scripts target an isolated Linux CUDA host. Use a fresh working copy, one idle RTX 3090, a compatible CUDA 12.4 driver and Python 3.12. Set `TR_INSTANCE` to the numeric ID of the intended container, independently of the host-supplied `CONTAINER_ID`. Preparation installs dependencies in a local virtual environment and may download the specified model weights. Review disk and memory needs before starting.

Run each command below **inside that suite's directory**, after creating its manifest. The preparation and launch steps are separate.

| Suite | Prepare | Start |
| --- | --- | --- |
| Transfer | `bash bench/prepare.sh` | `.env/bin/python -B bench/serial.py pilot`, then `.env/bin/python -B bench/serial.py study` after verifying the pilot |
| Ranking | `bash prepare.sh` | `.env/bin/python -B controller.py run` |
| Components | `bash prepare.sh` | `.env/bin/python -B launch.py run 3090` |
| Reports | `bash prepare.sh` | `.env/bin/python -B release.py run` |

The public controllers start fresh studies. They do not resume a historical machine session. Preserve any partial records after an interruption. For ranking, components and reports, pass the completed records directory and a new output path to the corresponding audit script. Keep the original manifest and inputs with the run. For transfer, the verifier takes the records directory and the source manifest.
