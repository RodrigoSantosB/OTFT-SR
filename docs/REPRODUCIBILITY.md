# Reproducing the paper

Every command below runs from the repository root. There are three levels, from cheapest to most
expensive:

1. rebuild the tables and figures from the run records in `runs/` (CPU only, about 10 min);
2. rebuild them from the raw logs on Zenodo (same tables; adds the per-sample programs and prompts);
3. rerun LLM-SR itself (GPU and a local LLM server; hours to days).

## 0. Environment

Python 3.11 was used.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt               # analysis, runners, llama.cpp client
pip install -r requirements-classic.txt       # only to rerun the PySR/gplearn/DEAP notebooks
pip install -r requirements-engine.txt        # only for the Hugging Face server in llm_engine/
```

## 1. Tables and figures from `runs/`

```bash
python analysis/build_paper_assets.py         # Tables II, IV-VI, Figs. 2-5, Supp. S1-S3 and Fig. S3
python analysis/otft_consistency_cost.py      # consistency check, run cost, monotonicity, KS tests
python analysis/plot_ood_bias.py              # Supp. Fig. S4
```

Outputs go to `results/paper_assets/{tables,figures,csv}`. To write straight into a LaTeX project
with `tabs/` and `images/` folders, pass `--out-dir <project>` to `build_paper_assets.py`.

By default the benchmark table covers the runs reported in the paper (1K runs with and without RAG,
10K runs without RAG). `--all-benchmark-runs` re-evaluates every run in `runs/benchmarks/`, and
`--skip-osc1` skips the slower Oscillation 1 refits used in Fig. 3a.

How a run is evaluated (`analysis/eval_utils.py`):

- a sample is valid when its logged score (negative training MSE) is finite and not positive; a
  positive score can only come from a program that returns complex values;
- the best program is the valid sample with the highest score;
- its parameters are refitted with BFGS on the training split until the logged training loss is
  recovered (`fit_bfgs(..., target_loss=...)`), then NMSE is computed on the test splits.

## 2. Tables and figures from the raw logs

Download and extract the Zenodo archives as described in [`DATA.md`](DATA.md). With `logs/`
present, `analysis/eval_utils.run_dir()` reads `logs/<run>` instead of `runs/<run>`, and the
commands of step 1 give the same tables.

`analysis/export_run_summaries.py` rebuilds `runs/` from `logs/`:

```bash
python analysis/export_run_summaries.py --raw-root logs --out-root runs
```

## 3. Rerunning LLM-SR

### 3.1 p-OTFT splits

The splits are already in `data/otft/synthetic_org{1..4}/`. To rebuild them from the simulated
curves in `data/otft/source/synthetic_inference_runs/`:

```bash
for n in 1 2 3 4; do python scripts/otft/prepare_synthetic_org$n.py; done
```

The output is byte-identical CSVs and a `curve_split_manifest.json` per device.

### 3.2 Smoke test (no LLM)

```bash
python scripts/otft/run_synthetic_org1.py --smoke --max-samples 3 --log-directory /tmp/otft_smoke
python -m unittest discover -s tests
```

### 3.3 LLM servers

The p-OTFT comparison runs used `llama-server` from llama.cpp (OpenAI-compatible API on port 8080)
with the GGUF models below. `scripts/serve/*.sh` expect `llama.cpp/` and `models/` under
`$LLAMA_DIR` (default `~/llm`).

| Script | Model file | Alias |
|---|---|---|
| `scripts/serve/mistral7b.sh` | `Mistral-7B-Instruct-v0.3-Q4_K_M.gguf` | `mistral-7b-instruct-v0.3` |
| `scripts/serve/qwen4.sh` | `Qwen4-35B-A3B-UD-IQ4_XS` | `qwen4-35b` |

Hardware: RTX 4060 8 GB, i7-10700K, 30 GB RAM. Qwen4 runs with partial CPU offload. The Mistral
script puts the whole model on the GPU by default; `NGL=fit` splits it between GPU and CPU when
the GPU is shared.

The benchmark runs and the initial p-OTFT runs used the Hugging Face server in `llm_engine/`
instead (see [`PROVENANCE.md`](PROVENANCE.md)):

```bash
python llm_engine/engine.py --model_path mistralai/Mistral-7B-Instruct-v0.3 --gpu_ids 0 --port 5000 --quantization
```

### 3.4 p-OTFT comparison runs (Tables V, VI; Fig. 5)

`scripts/run_llm_comparison.sh` starts the server of one model, runs Org1-Org4 with and without
RAG, and stops the server. Run one model at a time; port 8080 must be free.

```bash
# 100 samples (8 runs per model, about 3-4 h per model)
scripts/run_llm_comparison.sh qwen4
scripts/run_llm_comparison.sh mistral7b

# 1,000 samples (16 runs, about 45-63 h in total)
LOG_ROOT=logs/otft/budget1k MAX_SAMPLES=1000 scripts/run_llm_comparison.sh qwen4
LOG_ROOT=logs/otft/budget1k MAX_SAMPLES=1000 scripts/run_llm_comparison.sh mistral7b

# Check the run list first without starting anything
DRY_RUN=1 LOG_ROOT=logs/otft/budget1k MAX_SAMPLES=1000 scripts/run_llm_comparison.sh qwen4
```

Other variables: `ORGS="1 4"`, `VARIANTS="norag"`, `SEEDS="11 13"`, `PYTHON=.venv/bin/python`.
With `MAX_SAMPLES` above 100, the script refuses to write into the default 100-sample folder.

Each run writes `logs/otft/<budget>/org{N}_{qwen4|mistral7b}_{norag|rag}_s7/` with:

| File | Contents |
|---|---|
| `samples/samples_*.json` | every sampled program with its score and sampling/evaluation time |
| `run_manifest.json` | model file, quantization, context, llama.cpp build, sampling settings, seed, hardware, package versions, git state, call summary |
| `llm_calls.jsonl` | every request and response (latency, tokens, stop reason) |
| `rag_sources.json` | arXiv query and retrieved passages (RAG runs only) |
| `stdout.log` | runner output |

LLM-SR cannot resume a run midway. Rerunning the same command skips complete runs and moves an
incomplete one to `<dir>.incomplete-<timestamp>` before starting it again.

A single runner can also be called directly:

```bash
python scripts/otft/run_synthetic_org2.py --llm-backend openai --model qwen4-35b \
  --max-samples 100 --seed 7 --use-rag --log-directory logs/otft/budget100/org2_qwen4_rag_s7
```

### 3.5 Benchmarks (Table IV; Fig. 3a)

With the Hugging Face server of step 3.3 running on port 5000:

```bash
for p in oscillator1 oscillator2 bactgrow stressstrain; do
  python main.py --problem_name $p --spec_path specs/benchmarks/specification_${p}_numpy.txt \
    --log_path logs/benchmarks/${p}_mistral_1k_sem_rag --max_samples 1000 --seed 7
  python main.py --problem_name $p --spec_path specs/benchmarks/specification_${p}_numpy.txt \
    --log_path logs/benchmarks/${p}_mistral_1k_rag --max_samples 1000 --seed 7 --use_rag
  python main.py --problem_name $p --spec_path specs/benchmarks/specification_${p}_numpy.txt \
    --log_path logs/benchmarks/${p}_mistral_10k_sem_rag --max_samples 10000 --seed 7
done
```

The 10K run with RAG reported for Oscillation 1 is `runs/benchmarks/oscillator1_mistral_seed7_rag`.
The same commands work against the llama.cpp server with
`--llm_backend openai --llm_model mistral-7b-instruct-v0.3`.

### 3.6 Initial p-OTFT runs and baselines (Table V, rows "initial" and PySR/gplearn/DEAP)

These come from the notebooks in `analysis/notebooks/`:

- `otft_sr_synthetic_experimento.ipynb`, `org{2,3,4}_otft_sr_experimento.ipynb`: initial LLM-SR runs
  (seed 7, 100 samples, no RAG);
- `otft_sr_analise_logs.ipynb`, `org{2,3,4}_otft_sr_analise_logs.ipynb`: PySR, gplearn, and DEAP
  baselines, refit of the LLM-SR equation, and the files in `results/otft/Org*/`.

The notebooks are kept as they were run and use the paths of the original working folders. Their
outputs are in `results/otft/` and `runs/otft/initial/`; the scripts of step 1 read those.

## 4. Complex-valued programs

In the first 1K batch, Mistral-7B with RAG wrote programs that return complex numbers, following a
retrieved passage on complex conductivity. The original `evaluate` computed
`float(np.mean((pred - y) ** 2))`, which drops the imaginary part, so `Re[(a + ib)^2] = a^2 - b^2`
could be negative and the score positive (up to 3e73). These programs then led the buffer.

The specifications in `specs/otft/` now reject complex predictions (`np.iscomplexobj`), and
`analysis/eval_utils.py` counts positive scores as invalid. The four affected runs were redone with

```bash
VARIANTS=rag LOG_ROOT=logs/otft/budget1k MAX_SAMPLES=1000 scripts/run_llm_comparison.sh mistral7b
```

The original four runs are kept in the Zenodo archive under `logs/otft/budget1k_complex_exploit/`.
