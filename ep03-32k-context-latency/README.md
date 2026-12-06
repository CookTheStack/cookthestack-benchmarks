# CookTheStack EP03 — 32K context latency

Reproducibility files for EP03. The benchmark ran on an NVIDIA GeForce RTX 3080 Laptop GPU (16 GiB) with Qwen3-8B Q4_K_M and llama.cpp b12868 (3e23348af), CUDA 12.4.

The matrix covers 2K, 8K, 16K and 32K with five cold runs per variant and context. At 32K, median time to first token fell from 19.21 s to 7.78 s (59.5%). Median sampled peak VRAM held at 9,355 MiB with the same server context, then fell to 7,083 MiB (2.22 GiB saved) at a fitted context of 17,152 tokens. The first JSON object contained 180/180 exact codes across 60/60 runs. Zero responses passed the JSON-only check.

- `benchmark_context.py` and `benchmark_config.json` record the benchmark procedure, settings and GGUF hash.
- `report_benchmark.py` rebuilds the summary and chart data. `audit_recovery.py` verifies first-object recovery and strict JSON-only output.
- `results/benchmark_results.csv` and `.json` contain the 60 cold runs. `benchmark_run.json` records run metadata, and `benchmark_chart_data.csv` and `EP03_BENCHMARK_REPORT.md` contain the summaries.
- `results/ground_truth_*.json.gz` contain the exact synthetic prompts and expected codes. `EP03_RECOVERY_AUDIT.csv`, `.md` and `EP03_RECOVERY_AUDIT_TESTS.txt` contain the per-run audit, audit report and test log. Historical hashes in the report refer to the original inputs.
- `logs/` contains per-run VRAM samples, sanitized process arguments, server log excerpts and the CUDA smoke-test evidence.

Use Python 3.12. To replay the audit in a disposable copy, decompress each `results/ground_truth_*.json.gz` alongside its archive. Move `EP03_RECOVERY_AUDIT.csv`, `EP03_RECOVERY_AUDIT.md` and `EP03_RECOVERY_AUDIT_TESTS.txt` out of `results/` before running `python audit_recovery.py --test`, `python audit_recovery.py` and `python report_benchmark.py`.

For a fresh benchmark, put the matching GGUF at `models/Qwen3-8B-Q4_K_M.gguf` and the Windows CUDA build of llama.cpp b12868 with its dependencies in `runtime/llama-cuda/`. Ensure `nvidia-smi` is on PATH. Run `python benchmark_context.py` to smoke-test and `python benchmark_context.py --benchmark` to collect the matrix.
