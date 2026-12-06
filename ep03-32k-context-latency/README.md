# CookTheStack EP03 — 32K context latency

Reproducibility files for EP03. The benchmark ran on an NVIDIA GeForce RTX 3080 Laptop GPU (16 GiB) with Qwen3-8B Q4_K_M and llama.cpp b12868 (3e23348af), CUDA 12.4.

The cold-run matrix covers 2K, 8K, 16K and 32K, with five cases per context and three variants (full prompt, pruned at the same context size, and pruned with a fitted context size). Each run used a fresh server process. The 32K median time to first token dropped from 19.21 s to 7.78 s (59.5%) at the same server context size. Median sampled peak VRAM stayed at 9,355 MiB, then dropped to 7,083 MiB (2.22 GiB saved) when the server context was reduced to 17,152 tokens. All 180 expected codes were recovered from the first JSON object across 60/60 runs, while 0/60 responses passed the JSON-only check.

## Files

| Path | Contents |
| --- | --- |
| `benchmark_context.py`, `benchmark_config.json` | Benchmark runner and recorded settings, including the GGUF SHA-256. |
| `report_benchmark.py` | Rebuilds the benchmark report and chart data. |
| `audit_recovery.py` | Audits the first JSON object, exact code matches and trailing text. |
| `results/benchmark_results.csv`, `results/benchmark_results.json` | All 60 cold runs, including response text, timing and memory readings. |
| `results/benchmark_run.json`, `results/benchmark_chart_data.csv`, `results/EP03_BENCHMARK_REPORT.md` | Run metadata, aggregate data and the historical report. |
| `results/ground_truth_*.json.gz` | Losslessly compressed case manifests with the exact synthetic prompts and expected codes. |
| `results/EP03_RECOVERY_AUDIT.csv`, `results/EP03_RECOVERY_AUDIT.md`, `results/EP03_RECOVERY_AUDIT_TESTS.txt` | Per-run audit, audit report and test log. Historical file hashes in the report refer to the original inputs. |
| `logs/*-vram.csv`, `logs/*-process.json`, `logs/*.log` | Per-run VRAM samples, sanitized process arguments and selected llama.cpp diagnostics. The server logs are excerpts. |
| `logs/cuda-smoke-retry.json` | CUDA smoke-test evidence used by the report. |

## Reproduce

Use Python 3.12. To review the historical data, work in a disposable copy because the scripts write reports. Expand the manifests with:

```sh
python -c "import gzip; from pathlib import Path; [(p.with_suffix('')).write_bytes(gzip.decompress(p.read_bytes())) for p in Path('results').glob('ground_truth_*.json.gz')]"
```

Move the three generated `EP03_RECOVERY_AUDIT.*` outputs (CSV, Markdown and the separate `EP03_RECOVERY_AUDIT_TESTS.txt`) out of `results/` before re-running the audit and its tests. The audit opens those outputs in exclusive creation mode.

```sh
python audit_recovery.py --test
python audit_recovery.py
python report_benchmark.py
```

To collect new measurements, use a fresh copy. Put the matching GGUF at `models/Qwen3-8B-Q4_K_M.gguf` and place the Windows CUDA build of llama.cpp b12868 and its dependencies in `runtime/llama-cuda/`. Ensure `nvidia-smi` is on PATH. Run the smoke test with `python benchmark_context.py`, then collect the matrix with `python benchmark_context.py --benchmark`. Model weights, binaries and editing assets are omitted.

