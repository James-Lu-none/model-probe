# Pilot: structural vs functional dependence in Code LLMs

This directory implements `../code-llm-pilot.md` (v1.0). Use separate run directories for changes to model, precision, data or code. Legacy run directories without a frozen configuration cannot be resumed by this version.

## Setup

```bash
python -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install transformers accelerate huggingface_hub scikit-learn pandas pyarrow pyyaml scipy matplotlib pytest
```

Model: `Qwen/Qwen2.5-Coder-7B-Instruct`, revision `c03e6d358207e414f1eca0bb1891e29f1db0e242` (downloaded to the HF cache).

## Rerun

```bash
bash run_all.sh runs/cpu-fp32
PILOT_PYTHON=/path/to/cuda-venv/bin/python \
  bash run_all.sh /raid/your-project/runs/h100-bf16 --device cuda --dtype bfloat16 --threads 8
```

| Stage | Command | Outputs |
|---|---|---|
| 0 env | `src/env_info.py RUN` | `environment.json` |
| 1 data (CPU only) | `src/build_data.py --run RUN`, `pytest tests` | `programs.jsonl`, `splits.json`, `oracle_audit.json` |
| 2 smoke | `src/smoke.py --run RUN` | `smoke_report.md/json`, `prompt_examples.jsonl` |
| 3 dev | `src/model_run.py --split dev/train`, `src/collect.py`, `src/behavior_metrics.py RUN dev`, `src/probes.py --mode dev` | `dev_behavior.parquet`, `features/`, `dev_probes.csv`, `locked_config.yaml` |
| 4 test | `src/model_run.py --split test`, `collect`, `behavior_metrics RUN test`, `probes --mode test` | `test_behavior.parquet`, `test_probes.csv`, `test_probe_predictions.csv`, bootstrap reps |
| 5 report | `src/report.py RUN` | `pilot_report.md`, `figures/`, `pair_metrics.csv`, `bootstrap.csv`, `run_manifest.json` |

The run freezes `config.yaml` and records the actual pinned model/tokenizer snapshot and environment. Inference verifies checkpoint identity before resuming. A passing smoke test is required before train/dev inference, and test entry points verify the dev lock against input and source digests. Test scores do not feed model selection. CUDA mode uses the first visible device; select it within an existing allocation with `CUDA_VISIBLE_DEVICES`.

Smoke tolerances are fixed by dtype in `config.yaml`. The final answer-mapping check requires each test family/task's two encodings to reach balanced accuracy 0.50 and semantic agreement 0.60. These are pilot resource-allocation thresholds, not significance thresholds. Conflict tables distinguish explicit wrong answers and ties.

## Resources (measured, run01)

Intel Xeon Silver 4216 with 60 threads and no GPU. The model runs in FP32 because the CPU has no native BF16. Peak RSS is about 45 GB, so run only one model process at a time.

- Each program takes about 38 s: one shared-prefix forward plus 18 question prompts over a copied KV cache.
- The dev and test splits take about 3 h each.
- Train representations (prefix forward only) take well under 1 h.

## Truth-table follow-up

```bash
python src/truth_table_diagnostic.py --parent /path/to/completed-pilot --output /path/to/new-diagnostic
```

The follow-up asks for the eight output bits once per A/B program on the parent's dev and test splits. It uses the recorded model and BF16/FP32 settings, greedy generation, a 32-token budget, no tools, and no gold outputs in the prompt. The report distinguishes valid format, exact truth tables, correct dependence inferred from a possibly inexact table, and balanced accuracy with invalid answers counted as errors. `direct_*` columns are always the original parent's direct-question answers.

Pass `--model-id MODEL --revision FULL_COMMIT` to use another pinned checkpoint at the parent's precision. Each model has its own environment metadata and raw predictions. Devstral Small 2505 uses `mistral-common` for its official chat encoding, supplying the same single user message and no explicit system prompt. Other models use their own tokenizer chat template. This is a diagnostic on already evaluated templates.

To remove free-output formatting and the generation-length budget from scoring, run `src/truth_cell_scores.py` with the same arguments (optionally `--batch-size 24`). It scores 0 and 1 by their conditional log probabilities for each of the eight input settings independently. The implementation checks candidate tokenization against each model's native chat prefix. Tied cells get no credit and leave the derived table unresolved, but other correctly answered cells keep their credit. This changes both the presentation (eight separate questions) and decoding (forced choice), so differences from the original task measure their combined effect.

For a larger BF16 checkpoint with both H100s already allocated, add `--shard-gpus 2 --memory-limit-gib 74 --batch-size 1` and specify the model ID and full revision. The loader plans the map before reading weights, refuses CPU/disk offload, and records per-device weight and peak memory use. Qwen2.5-72B-Instruct is the general Instruct model, so this point changes both size and specialization relative to Qwen2.5-Coder.
