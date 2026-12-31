# Tangent Replay benchmark measurements

These CSV files contain selected measurements from completed RTX 3090 experiments. The units are seconds, GiB, logits and percentage points (pp). The files omit prompt text, token sequences, model weights, device identifiers and operational logs. They support checks of the reported comparisons. Repeating model inference requires separate inputs and code.

## Held-out ARC reports

- **report_attempts.csv** contains all 384 confirmation attempts, including misses. Each of two models used the same 24 groups. Each group contained two discovery questions and four held-out questions. Each method evaluated the same 256 masks for a given model and group in BF16. The group numbers are anonymous pairing indices. They do not identify questions.
- **report_rates.csv** summarizes the 16 method and model combinations. For a given model and method, multiply the number of matches by 3,600 and divide by the sum of charged seconds across all attempts. Search is part of production. Production includes proposal generation, search, selection, held-out measurements, verification and cleanup. Charged time adds the full reference cost. Never sum the three columns. The budget column counts matches in the longest initial sequence of groups that fits 405.6112754702569 seconds on Qwen3 or 319.199867194891 seconds on SmolLM2. This is retrospective time accounting.

A component entered the test set if at least eight of the ten best masks retained it. Ablation measures how much the target-minus-foil contrast falls when those components are removed. Restoration measures the increase when only those components are reinstated. Each reported effect subtracts the mean effect of four sets matched by component type and depth. A report matched when both means were within 0.0001 logits of the single-mask reference and independent checks passed. Winner, top-ten, component and full-bank checks are separate.

Method codes are native (one mask at a time), raw (batch of 64), fix16, fix32e, fix32g and fix64 (rescore the indicated number of masks), adaptive (expand the shortlist using a calibrated error bound) and replay (Tangent Replay). The two width-32 variants use eager execution and CUDA graph capture, respectively. The graph variant was selected on development prompts.

## Other comparisons

| File | Interpretation |
| --- | --- |
| architecture.csv | Mean time for a 256-mask search over four groups for each model and precision. Includes batching failures. Peak allocations include model weights. |
| pythia.csv | Search time difference at 10% retention and ratio of qualified mask counts at 20% retention over 60 seconds. Negative time differences and ratios above one favor Replay. The intervals use 95% and 98.33% confidence, respectively. |
| phi2_fixed_work.csv | Time difference for 1,024 masks at 10% retention, with paired 95% intervals. Negative values favor Replay. |
| phi2_budget.csv | Separate 60-second IOI study over 18 groups. Count ratio and agreement gap compare Replay with NNsight. Limits are one-sided 95% bounds. |
| phi2_deadlines.csv | Nine other groups per deadline. Agreement gaps are Replay minus NNsight, with lower limits adjusted for three comparisons. The margin is minus ten percentage points. |
| phi2_discovery.csv | Paired first-seed comparison over 40 name templates at a 90-second deadline. Matches count agreement with full Phi-2 on 24 held-out prompts. |
| rank_recovery.csv | Exact top-ten counts and mean time for the earlier Qwen3 BF16 study and a subsequent BF16 comparison. The initial study used separate ARC and name groups. The later study used new ARC questions. verify16 means fixed rescoring of 16 masks. |
| component_effects.csv | Earlier BF16 ARC groups. Adjusted effects compare Replay with matched controls. delta_fixed subtracts the adjusted effects of rescoring 16 masks. Intervals are two-sided 95% with an additional one-sided 95% lower limit. |
| scheduling_grid.csv | FP32 calibration and test cases. Missing ratios indicate an out-of-memory failure. Replay elapsed time in those rows is time to failure. Missing predictions indicate calibration rows. |
| memory_policy.csv | FP32 time saved relative to individual evaluation at each length. The peak reservations are maxima across all 24 workloads per model, repeated by length. |
| controlled_inputs.csv | Mean BF16 times for 64 masks per synthetic input, holding retention, length and shared prefix fixed within each comparison. |
| calibration.csv | Cumulative FP32 time through each sweep, including calibration once for the learned rule. The length rule uses Replay up to 256 tokens and the native graph thereafter. |

Short model names in the report and component studies refer to Qwen3-1.7B-Base and SmolLM2-1.7B. The earlier component study and the later report study used distinct ARC groups. Timing comparisons within a group share prompts. Reusing prompts across models does not create independent samples.
