# Data and raw logs

## In this repository

| Path | Contents | Origin |
|---|---|---|
| `data/benchmarks/{oscillator1,oscillator2,bactgrow,stressstrain}/` | `train.csv`, `test_id.csv`, `test_ood.csv` | LLM-SR benchmarks (Shojaee et al., 2025), unchanged |
| `data/otft/source/synthetic_inference_runs/Org{1..4}/` | transfer and output curves simulated with the virtual-source model | generated for this work |
| `data/otft/synthetic_org{1..4}/` | train / test-ID / test-OOD splits by curve, and `curve_split_manifest.json` | `scripts/otft/prepare_synthetic_org*.py` |
| `runs/` | per run: `samples.csv` (order, score, sampling and evaluation time of every sample), `best_program.py`, `run_manifest.json`, `rag_sources.json`, `llm_usage.csv` | exported from the raw logs by `analysis/export_run_summaries.py` |
| `results/otft/Org{1..4}/` | baseline and initial LLM-SR equations, refitted parameters, per-curve metrics | analysis notebooks |

The p-OTFT target is `log10(|I_D| / 1 A)`; the inputs are `|V_GS|` and `|V_DS|` in volts.

## Raw logs on Zenodo

DOI: **[10.5281/zenodo.25190495](https://doi.org/10.5281/zenodo.25190495)**

| File | Size | Files inside | Contents |
|---|---|---|---|
| `logs_benchmarks.tar.gz` | 11.7 MB | 58,093 | the 13 benchmark runs: every sampled program (`samples/*.json`), TensorBoard events, RAG sources |
| `logs_otft.tar.gz` | 17.6 MB | 22,195 | the 36 p-OTFT runs (initial, 100 and 1,000 samples), every LLM request and response (`llm_calls.jsonl`), llama-server logs, batch logs, and the four 1K runs discarded for the complex-output exploit (`budget1k_complex_exploit/`) |

Both archives unpack into `logs/`, in the same layout as `runs/`:

```bash
cd OTFT-SR
sha256sum -c SHA256SUMS            # from the Zenodo record
tar -xzf logs_benchmarks.tar.gz
tar -xzf logs_otft.tar.gz
ls logs/benchmarks logs/otft       # budget100 budget1k budget1k_complex_exploit initial
```

Once `logs/` exists, the analysis scripts read it instead of `runs/` (see
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md), step 2). The manifests inside the raw logs keep the
absolute paths of the machines where the runs were made; the copies in `runs/` are relative to the
repository.

## Licenses

The synthetic data, run records, raw logs, results, and PDFs are released under CC BY 4.0
([`LICENSE-DATA`](../LICENSE-DATA)). The benchmark data come from LLM-SR (MIT). The LLM outputs in
the logs were generated with Mistral-7B-Instruct-v0.3 (Apache 2.0) and Qwen4-35B-A3B.
