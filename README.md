# Pilot: structural vs functional dependence in Code LLMs

This directory implements `../code-llm-pilot.md` (v1.0). Each run lives in `runs/<run_id>/`, and new runs never overwrite old ones.

## Setup

```bash
python -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install transformers accelerate huggingface_hub scikit-learn pandas pyarrow pyyaml scipy matplotlib pytest
```

Model: `Qwen/Qwen2.5-Coder-7B-Instruct`, revision `c03e6d358207e414f1eca0bb1891e29f1db0e242` (downloaded to the HF cache).

## Rerun

```bash
bash run_all.sh runs/run01        # resumable; skips finished programs and data steps
```

| Stage | Command | Outputs |
|---|---|---|
| 0 env | `src/env_info.py RUN` | `environment.json` |
| 1 data (CPU only) | `src/build_data.py --run RUN`, `pytest tests` | `programs.jsonl`, `splits.json`, `oracle_audit.json` |
| 2 smoke | `src/smoke.py --run RUN` | `smoke_report.md/json`, `prompt_examples.jsonl` |
| 3 dev | `src/model_run.py --split dev/train`, `src/collect.py`, `src/behavior_metrics.py RUN dev`, `src/probes.py --mode dev` | `dev_behavior.parquet`, `features/`, `dev_probes.csv`, `locked_config.yaml` |
| 4 test | `src/model_run.py --split test`, `collect`, `behavior_metrics RUN test`, `probes --mode test` | `test_behavior.parquet`, `test_probes.csv`, `test_probe_predictions.csv`, bootstrap reps |
| 5 report | `src/report.py RUN` | `pilot_report.md`, `figures/`, `pair_metrics.csv`, `bootstrap.csv`, `run_manifest.json` |

`status.json` records the status, input hashes, seed and duration of each step.

## Resources (measured, run01)

Intel Xeon Silver 4216 with 60 threads and no GPU. The model runs in FP32 because the CPU has no native BF16. Peak RSS is about 45 GB, so run only one model process at a time.

- Each program takes about 38 s: one shared-prefix forward plus 18 question prompts over a copied KV cache.
- The dev and test splits take about 3 h each.
- Train representations (prefix forward only) take well under 1 h.
