"""Regenerate the tables and figures of the paper from the logged runs.

Usage (from the repository root)::

    python analysis/build_paper_assets.py [--all-benchmark-runs] [--skip-osc1] [--out-dir DIR]

Output goes to ``results/paper_assets/`` (``tables/``, ``figures/``, ``csv/``), or to
``--out-dir``, which may be a LaTeX project with ``tabs/`` and ``images/results/``.

No LLM is called. Every number comes from the run summaries in ``runs/`` (or the raw
logs in ``logs/`` when they have been downloaded from Zenodo; see docs/DATA.md), the
datasets in ``data/``, and the initial-run and baseline results in ``results/otft/``.
The script is idempotent and overwrites only its own outputs.

p-OTFT runs are configured in ``OTFT_RUNS`` (one table row per entry). The best
program of a run is the one with the highest logged score, refitted by BFGS from
ones (MAX_NPARAMS = 12) on the training split.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as E  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = E.REPO_ROOT
OUT_DEFAULT = ROOT / "results" / "paper_assets"
TABS = OUT_DEFAULT / "tables"
FIGS = OUT_DEFAULT / "figures"
AUDIT = OUT_DEFAULT / "csv"
OTFT_RESULTS = ROOT / "results" / "otft"   # initial LLM-SR run and baselines, per device
OTFT_SOURCE = E.OTFT_DATA / "source" / "synthetic_inference_runs"

ORGS = ("Org1", "Org2", "Org3", "Org4")

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
# Oscillation 1 runs (Table V rows and Fig. 3a).
OSC1_RUNS = [
    # key, label in Table V, legend label, log directory
    ("no_rag", "LLM-SR (Mistral, no RAG)", "Mistral, no RAG", E.run_dir("benchmarks/oscillator1_mistral_10k_sem_rag")),
    ("rag", "LLM-SR (Mistral+RAG)", "Mistral+RAG", E.run_dir("benchmarks/oscillator1_mistral_seed7_rag")),
]

# Values reported by Shojaee et al. and earlier local baseline runs (not recomputed here).
OSC1_FIXED_ROWS_TOP = [
    r"LLM-SR (Mixtral) & \cite{shojaee2025llm} & -- & $7.89\times10^{-8}$ & $2\times10^{-4}$ \\",
    r"LLM-SR (GPT-3.5) & \cite{shojaee2025llm} & -- & $4.65\times10^{-7}$ & $5\times10^{-4}$ \\",
    r"PySR & \cite{shojaee2025llm} & -- & $9\times10^{-4}$ & 0.3106 \\",
]
OSC1_FIXED_ROWS_BOTTOM = [
    r"PySR & This work & -- & $4.56\times10^{-5}$ & 0.0864 \\",
    r"gplearn & This work & -- & 0.227 & 0.469 \\",
]

# Benchmark run-name conditions of Table IV (used only for the audit CSV).
BENCHMARKS = ("oscillator1", "oscillator2", "bactgrow", "stressstrain")


@dataclass
class OtftRun:
    """One LLM-SR row of the p-OTFT tables.

    ``logs`` maps Org -> log directory. ``archived`` maps Org -> results
    directory whose ``model_specifications.json`` stores the selected program
    and its refitted parameters (used for the historical notebook runs).
    """

    label: str
    logs: dict = field(default_factory=dict)
    archived: dict = field(default_factory=dict)
    in_tables: bool = True
    in_figures: bool = False  # only the reference run is drawn in the figures
    model: str | None = None  # set for the new LLM x RAG comparison runs
    rag: bool | None = None
    budget: int = 100  # requested samples per run


ARCHIVED = {
    "Org1": "synthetic_org1_notebook",
    "Org2": "org2_synthetic_notebook",
    "Org3": "org3_synthetic_notebook",
    "Org4": "org4_synthetic_notebook",
}


def _new_runs(model: str, rag: str, budget: int = 100, seed: int = 7) -> dict:
    sub = {100: "", 1000: "budget1k", 10000: "budget10k"}[budget]
    sub = sub or "budget100"
    return {org: E.run_dir(f"otft/{sub}/org{org[-1]}_{model}_{rag}_s{seed}") for org in ORGS}


BUDGET_LABEL = {100: "", 1000: "1K", 10000: "10K"}
MODELS = (("mistral7b", "Mistral-7B"), ("qwen4", "Qwen4-35B-A3B"))


def _budget_runs(budget: int) -> list:
    """Comparison runs (model x RAG) for a sample budget; skipped later if their logs are absent."""
    tag = f"{BUDGET_LABEL[budget]}, " if BUDGET_LABEL[budget] else ""
    return [OtftRun(f"LLM-SR ({name}, {tag}{'RAG' if rag == 'rag' else 'no RAG'})",
                    logs=_new_runs(key, rag, budget), model=name, rag=(rag == "rag"), budget=budget)
            for key, name in MODELS for rag in ("norag", "rag")]


OTFT_RUNS: list[OtftRun] = [
    OtftRun(
        "LLM-SR (initial run)",
        logs={org: E.run_dir(f"otft/initial/{d}") for org, d in ARCHIVED.items()},
        archived={org: OTFT_RESULTS / org for org in ARCHIVED},
        in_figures=True,
    ),
    # New runs (added when their log directories exist): 100 samples, then larger budgets.
    *_budget_runs(100),
    *_budget_runs(1000),
    *_budget_runs(10000),
]
OTFT_MAX_NPARAMS = 12
BASELINES = ("PySR", "gplearn", "DEAP")

# --------------------------------------------------------------------------
# Plot style (IEEE: \textwidth = 7.16 in)
# --------------------------------------------------------------------------
TEXTWIDTH = 7.16
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7.5,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.0,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "axes.grid": True,
    "grid.linewidth": 0.3,
    "grid.alpha": 0.4,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})
SPLIT_COLORS = {"train": "0.55", "test_id": "#1f6fd1", "test_ood": "#e8512a"}
SPLIT_LABELS = {"train": "train", "test_id": "test ID", "test_ood": "test OOD"}
METHOD_COLORS = {"Ground truth": "#1f4fd1", "LLM-SR": "#d62728", "PySR": "#2a9d2a",
                 "gplearn": "#8e3fae", "DEAP": "#b8860b"}
TRAIN_DARK = "0.2"


def _save(fig, name: str) -> Path:
    path = FIGS / name
    fig.savefig(path, dpi=400)
    plt.close(fig)
    return path


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path}")


def _fmt_count(n: int) -> str:
    s = f"{n:,}"
    return s.replace(",", "{,}")


# ==========================================================================
# Oscillation 1 (Table V, Table IV cell, Fig. 3a)
# ==========================================================================
def build_osc1() -> dict:
    results = {}
    for key, label, legend, log_dir in OSC1_RUNS:
        r = E.evaluate_benchmark_run("oscillator1", log_dir)
        r["label"], r["legend"] = label, legend
        results[key] = r
        print(f"[osc1] {log_dir.name}: valid {r['n_valid']}/{r['n_total']}, "
              f"ID {r['ID_NMSE']:.6e}, OOD {r['OOD_NMSE']:.6e}")

    rows = [
        "% Columns: Method & Source & Valid samples & NMSE ID & NMSE OOD. Generated by analysis/build_paper_assets.py.",
        "% This work (LLM-SR): best logged program (max score = -train MSE) of each 10,001-sample run, refitted with",
        "% SciPy BFGS from np.ones(10) on train.csv and evaluated as NMSE = MSE/Var(a) on test_id/test_ood",
        "% (same procedure as notebooks/tabela1_resultados_experimentos.ipynb). Valid samples = samples with a",
        "% finite logged score / number of sample files. Runs: "
        + ", ".join(r[3].name for r in OSC1_RUNS) + ".",
        *OSC1_FIXED_ROWS_TOP,
    ]
    for key, label, _, _ in OSC1_RUNS:
        r = results[key]
        frac = 100.0 * r["n_valid"] / r["n_total"]
        rows.append(f"{label} & This work & {_fmt_count(r['n_valid'])}/{_fmt_count(r['n_total'])} "
                    f"({frac:.1f}\\%) & {E.fmt_sci_tex(r['ID_NMSE'])} & {E.fmt_sci_tex(r['OOD_NMSE'])} \\\\")
    rows += OSC1_FIXED_ROWS_BOTTOM
    _write(TABS / "tab_osc1_local.tex", "\n".join(rows) + "\n")
    r = results["no_rag"]
    print(f"[osc1] Table IV cell (10K; No RAG): {r['ID_NMSE']:.6e} & {r['OOD_NMSE']:.6e}")
    return results


def summarize_benchmark_runs() -> None:
    """Audit CSV with the notebook procedure applied to every local run."""
    import pandas as pd

    recs = []
    for d in sorted((E.RUNS_ROOT / "benchmarks").iterdir()):
        d = E.run_dir(f"benchmarks/{d.name}")
        prob = next((p for p in BENCHMARKS if p in d.name), None)
        if prob is None or not E.has_samples(d):
            continue
        try:
            r = E.evaluate_benchmark_run(prob, d)
            recs.append({k: r[k] for k in ("run", "problem", "n_valid", "n_total", "best_order",
                                            "best_score", "logged_train_nmse", "train_nmse",
                                            "ID_NMSE", "OOD_NMSE")})
        except Exception as exc:  # noqa: BLE001
            recs.append({"run": d.name, "problem": prob, "error": repr(exc)})
        print("[bench]", recs[-1])
    AUDIT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(recs).to_csv(AUDIT / "benchmark_local_runs.csv", index=False)
    build_benchmark_table(pd.DataFrame(recs))


BUDGETS = {101: "100", 1001: "1K", 10001: "10K"}


def _sci(v) -> str:
    return E.fmt_sci_tex(v, 3)


def build_benchmark_table(df) -> None:
    """Local LLM-SR rows of Table IV: one row per (budget, RAG) condition.

    The budget is read from the number of logged samples (requested budget + the initial
    program), RAG from the directory name. The Qwen2.5 pilot, interrupted runs (< 100 samples)
    and the 100-sample pilot runs are excluded. When a condition holds several runs, the one with
    the lowest *training* NMSE is kept (no test data used for selection).
    """
    df = df[df["error"].isna()] if "error" in df else df
    df = df[~df["run"].str.contains("qwen")].copy()
    df["budget"] = df["n_total"].map(BUDGETS)
    df = df[df["budget"].isin(["1K", "10K"])]
    df["rag"] = df["run"].str.endswith("_rag") & ~df["run"].str.endswith("_sem_rag")
    lines = ["% Local LLM-SR rows of Table IV (columns: Osc1 ID & OOD & Osc2 ID & OOD & E. coli ID & OOD & Stress-Strain ID & OOD).",
             "% One run per cell; refit recovers the logged training score (analysis/eval_utils.py, fit_bfgs with target_loss).",
             "% Generated by analysis/build_paper_assets.py"]
    for budget in ("1K", "10K"):
        for rag in (False, True):
            sub = df[(df["budget"] == budget) & (df["rag"] == rag)]
            if sub.empty:
                continue
            cells = []
            for prob in BENCHMARKS:
                runs = sub[sub["problem"] == prob]
                if runs.empty:
                    cells += ["--", "--"]
                    continue
                r = runs.loc[runs["logged_train_nmse"].idxmin()]
                cells += [_sci(r["ID_NMSE"]), _sci(r["OOD_NMSE"])]
            label = f"LLM-SR (Mistral-7B; {budget}; {'RAG' if rag else 'no RAG'})"
            lines.append(label + " & " + " & ".join(cells) + r" \\")
    _write(TABS / "tab_benchmark_local.tex", "\n".join(lines) + "\n")


# ==========================================================================
# p-OTFT evaluation
# ==========================================================================
@dataclass
class OrgData:
    frames: dict
    X: dict
    y: dict


def load_org(org: str) -> OrgData:
    frames = {s: E.read_otft_split(org, s) for s in E.SPLITS}
    X, y = {}, {}
    for s, f in frames.items():
        X[s], y[s] = E.otft_xy(f)
    return OrgData(frames, X, y)


def evaluate_otft_runs(data: dict) -> list[dict]:
    """Evaluate every configured run; returns one record per (run, org)."""
    records = []
    for run in OTFT_RUNS:
        for org in ORGS:
            log_dir = Path(run.logs.get(org, "")) if run.logs.get(org) else None
            arch = run.archived.get(org)
            try:
                if arch is not None:
                    spec = json.loads((Path(arch) / "model_specifications.json").read_text(encoding="utf-8"))
                    cand = spec["equacao_candidata_LLM_SR"]
                    r = E.evaluate_otft_run(org, log_dir, n_params=OTFT_MAX_NPARAMS,
                                            params=cand["parametros_reajustados_treino"],
                                            source=cand["fonte"])
                elif log_dir is not None and E.has_samples(log_dir):
                    r = E.evaluate_otft_run(org, log_dir, n_params=OTFT_MAX_NPARAMS)
                else:
                    continue
            except Exception as exc:  # noqa: BLE001
                print(f"[otft] {run.label} {org}: failed ({exc!r})")
                continue
            r["run"] = run
            r["pred"] = {s: E.predict(r["func"], data[org].X[s], r["params"]) for s in E.SPLITS}
            records.append(r)
            print(f"[otft] {run.label:28s} {org}: valid {r['n_valid']}/{r['n_total']} "
                  f"NMSE ID {r['ID_NMSE']:.4g} OOD {r['OOD_NMSE']:.4g}")
    return records


def load_baseline_models() -> dict:
    out = {}
    for org, d in ARCHIVED.items():
        sec = E.parse_selected_equations(OTFT_RESULTS / org / "selected_equations.txt")
        out[org] = E.load_baselines(sec)
    return out


def _bold_min(values: list[list[float]], fmt) -> list[list[str]]:
    arr = np.array([[np.nan if v is None else v for v in row] for row in values], float)
    cells = [[fmt(v) if v is not None and np.isfinite(v) else "--" for v in row] for row in values]
    for j in range(arr.shape[1]):
        col = arr[:, j]
        if np.all(~np.isfinite(col)):
            continue
        best = np.nanmin(col)
        for i in range(arr.shape[0]):
            if np.isfinite(arr[i, j]) and cells[i][j] == fmt(best):
                cells[i][j] = f"{{\\boldmath{cells[i][j]}}}"
    return cells


def _fmt3(v: float) -> str:
    return E.fmt_sci_tex(v, 3)


def build_otft_tables(records: list[dict], baselines: dict, data: dict) -> dict:
    """NMSE, RMSE and KS tables (rows only)."""
    labels = []
    ks_labels: set = set()  # KS table: reference run (the one drawn in the figures) + baselines
    vals = {"NMSE": [], "RMSE": [], "KS": []}
    preds_by_label = {}
    for run in OTFT_RUNS:
        recs = {r["org"]: r for r in records if r["run"] is run}
        if not recs or not run.in_tables:
            continue
        labels.append(run.label)
        if run.in_figures:
            ks_labels.add(run.label)
        preds_by_label[run.label] = {org: recs[org]["pred"] if org in recs else None for org in ORGS}
    for name in BASELINES:
        labels.append(name)
        ks_labels.add(name)
        preds_by_label[name] = {}
        for org in ORGS:
            m = baselines[org].get(name)
            preds_by_label[name][org] = ({s: m.predict(data[org].X[s]) for s in E.SPLITS}
                                         if m is not None else None)
    ks_full = {}
    for label in labels:
        row = {"NMSE": [], "RMSE": [], "KS": []}
        for org in ORGS:
            p = preds_by_label[label][org]
            for s in ("test_id", "test_ood"):
                if p is None:
                    for k in row:
                        row[k].append(None)
                    continue
                y = data[org].y[s]
                row["NMSE"].append(E.nmse(y, p[s]))
                row["RMSE"].append(E.rmse(y, p[s]))
                row["KS"].append(float(ks_2samp(p[s], y).statistic))
            if p is not None:
                for s in E.SPLITS:
                    ks_full[(label, org, s)] = float(ks_2samp(p[s], data[org].y[s]).statistic)
        for k in vals:
            vals[k].append(row[k])

    header = "% Columns: Org1 ID & Org1 OOD & Org2 ID & Org2 OOD & Org3 ID & Org3 OOD & Org4 ID & Org4 OOD. Generated by analysis/build_paper_assets.py"
    notes = {
        "NMSE": "% Pooled NMSE = MSE/Var(y) over all points of the split (= 1 - R^2), target log10(|ID|/A).",
        "RMSE": "% Pooled RMSE (decades) over all points of the split, target log10(|ID|/A).",
        "KS": "% Two-sample Kolmogorov-Smirnov statistic D between predicted and simulated log10(|ID|/A) over all points of the split\n"
              "% (scipy.stats.ks_2samp; 0 = identical empirical distributions, lower is better).",
    }
    files = {"NMSE": "tab_otft_nmse.tex", "RMSE": "tab_otft_rmse.tex", "KS": "tab_otft_ks.tex"}
    for key, fname in files.items():
        keep = [i for i, lab in enumerate(labels) if key != "KS" or lab in ks_labels]
        cells = _bold_min([vals[key][i] for i in keep], _fmt3)
        lines = [notes[key], header]
        for label, row in zip([labels[i] for i in keep], cells):
            lines.append(f"{label} & " + " & ".join(row) + r" \\")
        _write(TABS / fname, "\n".join(lines) + "\n")

    AUDIT.mkdir(parents=True, exist_ok=True)
    with open(AUDIT / "otft_ks_all_splits.csv", "w", encoding="utf-8") as fh:
        fh.write("method,org,split,ks_D\n")
        for (label, org, s), v in ks_full.items():
            fh.write(f"{label},{org},{s},{v:.6f}\n")
    return {"labels": labels, "vals": vals, "preds": preds_by_label}


# ==========================================================================
# Fig. 3: convergence
# ==========================================================================
def build_convergence(osc1: dict, records: list[dict], data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.15))
    _, ytr = E.read_benchmark_split("oscillator1", "train")
    var_a = float(np.var(ytr))
    colors = {"no_rag": "#7b3294", "rag": "#1f6fd1"}
    for key, _, legend, log_dir in OSC1_RUNS:
        samples = E.load_samples(log_dir)
        idx, best = E.best_so_far(samples)
        nv, nt = E.valid_count(samples)
        ok = np.isfinite(best)
        ax1.plot(idx[ok], best[ok] / var_a, drawstyle="steps-post", color=colors[key], lw=1.1,
                 label=f"{legend} (valid {100 * nv / nt:.1f}%)")
    ax1.set_yscale("log")
    ax1.set_xlim(0, 10000)
    ax1.set_xlabel("Sample index")
    ax1.set_ylabel("Best-so-far train NMSE")
    ax1.set_title("(a) Oscillation 1, 10,001 samples per run")
    ax1.legend(loc="upper right")

    org_colors = dict(zip(ORGS, ("#1f6fd1", "#e8512a", "#2a9d2a", "#8e3fae")))
    for r in records:
        if not r["run"].in_figures or r["log_dir"] in (None, "None"):
            continue
        samples = E.load_samples(r["log_dir"])
        idx, best = E.best_so_far(samples)
        var_y = float(np.var(data[r["org"]].y["train"]))
        nv, nt = E.valid_count(samples)
        ok = np.isfinite(best)
        ax2.plot(idx[ok], best[ok] / var_y, drawstyle="steps-post", color=org_colors[r["org"]], lw=1.1,
                 label=f"{r['org']} (valid {100 * nv / nt:.0f}%)")
    ax2.set_yscale("log")
    ax2.set_xlim(0, 100)
    ax2.set_ylim(1e-2, 1)
    ax2.set_xlabel("Sample index")
    ax2.set_ylabel("Best-so-far train NMSE")
    ax2.set_title(r"(b) Synthetic p-OTFTs, target $\log_{10}|I_D|$, 101 samples per device")
    ax2.legend(loc="upper right", ncol=2)
    from matplotlib.ticker import LogLocator, NullFormatter

    for ax in (ax1, ax2):
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
        ax.yaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout(w_pad=1.5)
    _save(fig, "fig_convergence.pdf")


# ==========================================================================
# Fig. 4: output curves, linear scale
# ==========================================================================
def _si_scale(max_amp: float) -> tuple[float, str]:
    for factor, prefix in ((1e-3, "mA"), (1e-6, r"$\mu$A"), (1e-9, "nA"), (1e-12, "pA")):
        if max_amp >= factor:
            return factor, prefix
    return 1e-15, "fA"


def build_otft_fit(records: list[dict], data: dict, orgs=("Org1", "Org4")) -> None:
    ref = {r["org"]: r for r in records if r["run"].in_figures}
    fig, axes = plt.subplots(1, len(orgs), figsize=(TEXTWIDTH, 2.5))
    for ax, org, letter in zip(axes, orgs, "ab"):
        r = ref[org]
        curves = []
        for s in E.SPLITS:
            f = data[org].frames[s]
            for cid, g in f[f["curve_family"] == "output"].groupby("curve_id"):
                g = g.sort_values("VDS_abs_V")
                X = g[list(E.OTFT_FEATURES)].to_numpy(float)
                ypred = E.predict(r["func"], X, r["params"])
                curves.append((s, float(g["fixed_voltage_abs_V"].iloc[0]), g["VDS_abs_V"].to_numpy(),
                               10 ** g[E.OTFT_TARGET].to_numpy(), 10 ** ypred))
        max_amp = max(max(c[3].max(), c[4].max()) for c in curves)
        factor, unit = _si_scale(max_amp)
        for s, vg, vd, idat, ipred in curves:
            col = SPLIT_COLORS[s]
            step = max(1, len(vd) // 22)
            ax.plot(vd[::step], idat[::step] / factor, "o", ms=2.3, mfc="none", mew=0.6, color=col)
            ax.plot(vd, ipred / factor, "-", lw=1.0, color=col)
        # label |V_GS| at the right end of the data, skipping overlapping labels
        xmax = max(c[2].max() for c in curves)
        ymax_axis = max_amp / factor * 1.05
        placed = []
        for s, vg, vd, idat, ipred in sorted(curves, key=lambda c: -c[3][-1]):
            yv = idat[-1] / factor
            if any(abs(yv - p) < 0.035 * ymax_axis for p in placed):
                continue
            placed.append(yv)
            ax.annotate(f"{vg:g}", (xmax, yv), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=5.5, color=SPLIT_COLORS[s])
        ax.set_xlim(0, xmax * 1.07)
        ax.set_ylim(bottom=0)
        ax.set_xlabel(r"$|V_{DS}|$ (V)")
        ax.set_ylabel(rf"$|I_D|$ ({unit})")
        ax.set_title(rf"({letter}) {org}, output curves (labels: $|V_{{GS}}|$ in V)")
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=SPLIT_COLORS[s], label=SPLIT_LABELS[s]) for s in E.SPLITS]
    handles += [Line2D([], [], ls="none", marker="o", mfc="none", color="k", ms=3, label="VSED data"),
                Line2D([], [], color="k", label="LLM-SR")]
    fig.tight_layout(w_pad=1.5, rect=(0, 0.07, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, 0.0))
    _save(fig, "fig_otft_fit.pdf")


# ==========================================================================
# Distribution adherence figure (cf. Fig. 5 of Shojaee et al.)
# ==========================================================================
def build_distribution(records: list[dict], tables: dict, data: dict, orgs=("Org1", "Org4")) -> None:
    rows = ["Ground truth", "LLM-SR", "PySR", "gplearn"]
    preds = dict(tables["preds"])
    ref = next(run.label for run in OTFT_RUNS if run.in_figures)
    preds["LLM-SR"] = preds[ref]
    fig, axes = plt.subplots(len(rows), 2 * len(orgs), figsize=(TEXTWIDTH, 4.3), sharex="col")
    for b, org in enumerate(orgs):
        d = data[org]
        ood = d.frames["test_ood"]
        # shaded band: fixed biases of the OOD curves (|V_GS| of output curves, |V_DS| of transfer curves)
        shade = {}
        for v, fam in ((0, "output"), (1, "transfer")):
            fixed = ood.loc[ood["curve_family"] == fam, "fixed_voltage_abs_V"]
            shade[v] = (fixed.min() - 1.0, fixed.max() + 1.0) if len(fixed) else None
        allvals = []
        for i, row in enumerate(rows):
            for v in range(2):
                ax = axes[i, 2 * b + v]
                for s in ("train", "test_id", "test_ood"):
                    x = d.X[s][:, v]
                    yv = d.y[s] if row == "Ground truth" else preds[row][org][s]
                    allvals.append(yv)
                    col = TRAIN_DARK if s == "train" else METHOD_COLORS[row]
                    ax.scatter(x, yv, s=0.7 if s == "train" else 1.1, color=col,
                               alpha=0.55 if s == "train" else 0.6, linewidths=0, rasterized=True)
                xmax = max(d.X[s][:, v].max() for s in E.SPLITS)
                if shade[v] is not None:
                    ax.axvspan(*shade[v], color="0.85", zorder=0, lw=0)
                ax.set_xlim(0, xmax * 1.02)
                ax.grid(False)
                if i == len(rows) - 1:
                    ax.set_xlabel(rf"{org}: $|V_{{{'GS' if v == 0 else 'DS'}}}|$ (V)")
                if v == 1:
                    ax.tick_params(labelleft=False)
        lo = min(np.nanmin(a) for a in allvals)
        hi = max(np.nanmax(a) for a in allvals)
        lo = max(lo, np.nanmin(np.concatenate([d.y[s] for s in E.SPLITS])) - 2.0)
        pad = 0.05 * (hi - lo)
        for i in range(len(rows)):
            for v in range(2):
                axes[i, 2 * b + v].set_ylim(lo - pad, hi + pad)
    for i, row in enumerate(rows):
        axes[i, 0].set_ylabel(f"{row}\n" + r"$\log_{10}|I_D|$", fontsize=6.5)
        axes[i, 2].set_ylabel(r"$\log_{10}|I_D|$", fontsize=6.5)
    fig.tight_layout(h_pad=0.3, w_pad=0.4)
    _save(fig, "fig_otft_distribution.pdf")


# ==========================================================================
# Discovered-equation figure (cf. Fig. 4 of Shojaee et al.)
# ==========================================================================
def _sympy_numpy_shim():
    import sympy as sp

    class _NP:
        exp, log, sqrt, sin, cos, tanh, tan = sp.exp, sp.log, sp.sqrt, sp.sin, sp.cos, sp.tanh, sp.tan
        abs = absolute = staticmethod(sp.Abs)
        log10 = staticmethod(lambda x: sp.log(x, 10))
        power = staticmethod(lambda a, b: a ** b)
        arctan = sp.atan
        sign = sp.sign
        square = staticmethod(lambda a: a ** 2)
        pi, e = sp.pi, sp.E
        ndarray = object

        @staticmethod
        def asarray(x, *a, **k):
            return x

    return _NP()


def program_to_sympy(source: str, params, vg, vd):
    import sympy as sp

    ns = {"np": _sympy_numpy_shim()}
    exec(source, ns)
    p = [sp.Float(float(v), 15) for v in params]
    p += [sp.Float(1.0)] * (OTFT_MAX_NPARAMS - len(p))
    return sp.sympify(ns["equation"](vg, vd, p))


def _round_expr(expr, sig=3):
    """Round every float to ``sig`` significant figures; +-1.0 become integers."""
    import sympy as sp

    rep = {}
    for f in expr.atoms(sp.Float):
        v = float(f"{float(f):.{sig}g}")
        rep[f] = sp.Integer(int(v)) if v in (1.0, -1.0, 0.0) else sp.Float(v, 15)
    return expr.xreplace(rep)


def _latex_printer():
    from sympy.printing.latex import LatexPrinter

    class P(LatexPrinter):
        def _print_Float(self, expr):
            return _num_tex(float(expr))

    return P({"mul_symbol": None})


def _num_tex(v: float) -> str:
    if v == 0:
        return "0"
    a = abs(v)
    if 1e-2 <= a < 1e4:
        s = f"{v:#.3g}".rstrip(".")
        if "e" in s:
            s = f"{v:.0f}"
        return s
    m, e = f"{v:.2e}".split("e")
    m = m.rstrip("0").rstrip(".")
    return rf"{m}\!\times\!10^{{{int(e)}}}"


def _term_parts(t, syms):
    """Return (sort_key, sign, latex) for one additive term (rational terms made monic)."""
    import sympy as sp

    printer = _latex_printer()
    n, d = sp.fraction(sp.together(t))
    if d.free_symbols & set(syms):
        poly_d = sp.Poly(sp.expand(d), *syms)
        terms = sorted(poly_d.terms(), key=lambda kv: (-sum(kv[0]), kv[0]))
        lc = terms[0][1]
        n, d = sp.expand(n / lc), sp.expand(d / lc)
        n, d = _round_expr(n), _round_expr(d)
        sign = "+"
        if n.is_number and n < 0:
            sign, n = "-", -n
        elif not n.is_number:
            pn = sp.Poly(n, *syms)
            if all(c < 0 for c in pn.coeffs()):
                sign, n = "-", sp.expand(-n)
        tex = rf"\frac{{{printer.doprint(n)}}}{{{printer.doprint(d)}}}"
        return (1, 0), sign, tex
    t = _round_expr(t)
    if t.is_number:
        v = float(t)
        return (2, 0), ("-" if v < 0 else "+"), _num_tex(abs(v))
    coeff, rest = t.as_coeff_Mul()
    sign = "-" if coeff < 0 else "+"
    tex = printer.doprint(sp.Abs(coeff) * rest if coeff < 0 else t)
    try:
        deg = sp.Poly(rest, *syms).total_degree()
    except sp.PolynomialError:
        deg = 0
    return (0, -deg), sign, tex


def expr_tex(expr, syms, max_chars=70) -> str:
    """LaTeX of a sum, ordered (polynomial terms by degree, rational terms, constant)
    and broken into aligned lines of at most ~max_chars characters."""
    import sympy as sp

    parts = [_term_parts(t, syms) for t in sp.Add.make_args(expr)]
    parts.sort(key=lambda p: p[0])
    lines, cur = [], ""
    for k, (_, sign, tex) in enumerate(parts):
        if k == 0:
            tok = ("-" if sign == "-" else "") + tex
        else:
            tok = f" {sign} {tex}"
        visible = len(re.sub(r"\\[a-z!]+|[{}^_]", "", cur + tok))
        if cur and visible > max_chars:
            lines.append(cur)
            cur = f"{sign} {tex}"
        else:
            cur += tok
    lines.append(cur)
    if len(lines) == 1:
        return lines[0]
    return r"\begin{aligned}&" + r"\\&\quad ".join(lines) + r"\end{aligned}"


def simplest_form(expr, syms):
    """Pick the shortest LaTeX among a few equivalent sympy forms (3 s.f.)."""
    import sympy as sp

    cands = [expr]
    for f in (sp.simplify, sp.cancel, sp.expand):
        try:
            cands.append(f(expr))
        except Exception:  # noqa: BLE001
            pass
    if len(expr.free_symbols) == 1:
        try:
            cands.append(sp.apart(sp.cancel(expr), list(expr.free_symbols)[0]))
        except Exception:  # noqa: BLE001
            pass
    out = []
    for c in cands:
        try:
            tex = expr_tex(c, syms, 10**6)
            out.append((len(tex), c))
        except Exception:  # noqa: BLE001
            continue
    return min(out, key=lambda t: t[0])[1]


def _vsed_params(org: str) -> dict:
    idx = json.loads((OTFT_SOURCE / org / "index_generated.json")
                     .read_text(encoding="utf-8"))
    p = dict(idx[0]["params"])
    tab = (TABS / "tab_vsed_params.tex").read_text(encoding="utf-8")
    m = re.search(rf"^{org} &.*$", tab, re.M)
    if m:
        cols = [c.strip() for c in m.group(0).split("&")]
        p["IDLEAK_TEX"] = cols[5].strip("$")
    return p


_CODE_WIDTH = 72


def _wrap_line(line: str, width: int = _CODE_WIDTH) -> list[str]:
    """Break a long Python line at top-level ' + ' / ' - ' / ' * ' / ', ' with a hanging indent."""
    if len(line) <= width:
        return [line]
    indent = len(line) - len(line.lstrip())
    cont = " " * (indent + 4)
    out, cur = [], line
    while len(cur) > width:
        depth, cut = 0, -1
        for i, ch in enumerate(cur[:width]):
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            elif i > indent + 8 and cur[i:i + 3] in (" + ", " - ") and depth <= 1:
                cut = i
            elif i > indent + 8 and cur[i:i + 2] == ", " and depth <= 2:
                cut = i + 1
        if cut <= 0:
            break
        out.append(cur[:cut].rstrip())
        cur = cont + cur[cut:].lstrip()
    out.append(cur)
    return out


def _pretty_code(source: str) -> str:
    """Readable listing: short names (Vg, Vd, p), no docstrings, ASCII comments only, wrapped lines."""
    src = re.sub(r'"""[\s\S]*?"""', "", source)
    src = (src.replace("gate_voltage_abs", "Vg").replace("drain_voltage_abs", "Vd")
              .replace("parameters", "p"))
    lines = []
    for line in src.splitlines():
        if not line.strip() or re.fullmatch(r"\s*p\s*=\s*p\s*", line):
            continue
        if any(ord(ch) > 127 for ch in line):
            line = line.split("#")[0].rstrip()
            if not line.strip() or any(ord(ch) > 127 for ch in line):
                continue
        line = line.rstrip()
        if line.lstrip().startswith("def "):
            line = re.sub(r":\s*np\.ndarray", "", line).replace(" -> np.ndarray", "")
        lines.extend(_wrap_line(line))
    return "\n".join(lines)


def _fitted_threshold(source: str, params) -> float | None:
    """Value of the fitted threshold in a clipped gate overdrive max(Vg - Vt, 0), if any."""
    src = (re.sub(r'"""[\s\S]*?"""', "", source).replace("gate_voltage_abs", "Vg")
           .replace("parameters", "p"))
    m = re.search(r"np\.maximum\(\s*(\w+)\s*-\s*([^,]+?)\s*,\s*0", src)
    if not m:
        return None
    rhs = m.group(2).strip()
    k = re.search(r"p\[(\d+)\]", rhs)
    use_abs = "abs" in rhs
    if not k:  # a named variable, e.g. Vt = np.abs(p[0])
        a = re.search(rf"^\s*{re.escape(rhs)}\s*=\s*(.+)$", src, re.M)
        if not a or "exp" in a.group(1):
            return None
        k = re.search(r"p\[(\d+)\]", a.group(1))
        use_abs = "abs" in a.group(1)
        if not k:
            return None
    v = float(params[int(k.group(1))])
    return abs(v) if use_abs else v


def _gt_thumbnail(org: str, data: dict) -> str:
    """Small plot of the simulated transfer curves (log10|I_D| vs |V_GS|), Fig. 4(a)-style."""
    d = data[org]
    vth = float(_vsed_params(org)["VTHO"])
    fig, ax = plt.subplots(figsize=(1.45, 1.05))
    for s in ("train", "test_id", "test_ood"):
        f = d.frames[s]
        f = f[f["curve_family"] == "transfer"]
        for _, c in f.groupby("curve_id"):
            c = c.sort_values("VGS_abs_V")
            ax.plot(c["VGS_abs_V"], c["log10_ID_abs_A"], color=SPLIT_COLORS[s], lw=0.6)
    ax.axvline(vth, color="k", ls="--", lw=0.5)
    ax.text(vth, ax.get_ylim()[0], r" $V_{th0}$", fontsize=5.5, va="bottom")
    ax.set_xlabel(r"$|V_{GS}|$ (V)", fontsize=5.5, labelpad=1)
    ax.set_ylabel(r"$\log_{10}|I_D|$", fontsize=5.5, labelpad=1)
    ax.tick_params(labelsize=5, pad=1, length=2)
    ax.grid(False)
    name = f"fig_otft_gt_{org.lower()}.pdf"
    _save(fig, name)
    return name


def build_equation_figures(records: list[dict], baselines: dict, data: dict) -> None:
    import sympy as sp

    vg, vd = sp.symbols("V_G V_D", positive=True)
    ref = {r["org"]: r for r in records if r["run"].in_figures}
    # Qwen4 program per device: the Qwen4 run (no RAG / RAG) with the best *training* score
    qwen = {}
    for r in records:
        if (r["run"].model == "Qwen4-35B-A3B" and r["run"].budget == 100
                and r.get("best_score") is not None):
            if r["org"] not in qwen or r["best_score"] > qwen[r["org"]]["best_score"]:
                qwen[r["org"]] = r
    num = lambda v: _num_tex(float(v))  # noqa: E731

    def gt_block(org):
        p = _vsed_params(org)
        thumb = _gt_thumbnail(org, data)
        return "\n".join([
            r"\begin{minipage}[t]{0.215\textwidth}\vspace{0pt}\centering",
            rf"{{\small\textbf{{{org}}}}}\\[1pt]",
            rf"\includegraphics[width=\linewidth]{{images/results/{thumb}}}\\[2pt]",
            r"\raggedright\scriptsize",
            r"$I_D = I_{leak} + W J_{th}\, q^{L} F_{sat}$\\[1pt]",
            r"$q=\ln\!\left[1+e^{(V_G-V_{tp})/(N\phi_t)}\right]$\\[1pt]",
            r"$V_{tp}=V_{th0}+\Delta V_D$\\[3pt]",
            rf"$V_{{th0}}={num(p['VTHO'])}$~V, $\Delta={num(p['DELTA'])}$\\",
            rf"$N={num(p['N'])}$, $L={num(p['L'])}$\\",
            rf"$V_{{crit}}={num(p['VGCRIT'])}$~V\\",
            rf"$I_{{leak}}={p.get('IDLEAK_TEX', '--')}$~A",
            r"\end{minipage}",
        ])

    def fitted_box(inner: str, green: bool) -> str:
        col = "green!12" if green else "black!5"
        return (rf"\begin{{tcolorbox}}[enhanced,colback={col},colframe={col},boxrule=0pt,arc=1.5pt,"
                r"left=2pt,right=2pt,top=1pt,bottom=1pt,before skip=2pt,after skip=0pt]" + "\n"
                + inner + "\n" + r"\end{tcolorbox}")

    def program_block(label: str, sub: str, r: dict, org: str) -> str:
        code = _pretty_code(r["best_function"])
        vt = _fitted_threshold(r["best_function"], r["params"])
        vth0 = float(_vsed_params(org)["VTHO"])
        form_tex = None
        try:
            expr = program_to_sympy(r["best_function"], r["params"], vg, vd)
            if sp.count_ops(expr) <= 45:
                form = sp.expand(expr) if expr.is_polynomial(vg, vd) else simplest_form(expr, (vg, vd))
                form_tex = (r"\adjustbox{max width=\linewidth}{$\displaystyle \hat y = "
                            + expr_tex(form, (vg, vd), 46) + "$}")
        except Exception:  # noqa: BLE001  (max/min/log1p etc. are not mapped to SymPy)
            form_tex = None
        if vt is not None:
            thr = (rf"fitted threshold $V_t = {num(vt)}$~V "
                   rf"(generator $V_{{th0}} = {num(vth0)}$~V)")
            inner = (form_tex + r"\\[1pt]" + thr) if form_tex else thr
        else:
            inner = form_tex or "fitted form not shown (no closed form in SymPy)"
        return "\n".join([
            rf"{{\color{{red!75!black}}\textbf{{\small LLM-SR ({label})}}}}\hfill{{\scriptsize\color{{black!60}} {sub}}}\par\vspace{{1pt}}",
            r"\begin{lstlisting}[style=eqprog]",
            code,
            r"\end{lstlisting}",
            r"{\scriptsize " + fitted_box(inner, vt is not None) + "}",
        ])

    def llmsr_block(org):
        blocks = [program_block("initial run", r"Mistral-7B, no RAG", ref[org], org)]
        if org in qwen:
            q = qwen[org]
            blocks.append(program_block("Qwen4-35B-A3B", "RAG" if q["run"].rag else "no RAG", q, org))
        return "\n".join([
            r"\begin{minipage}[t]{0.505\textwidth}\vspace{0pt}",
            r"\begin{tcolorbox}[enhanced,colback=white,colframe=black!45,boxrule=0.5pt,arc=4pt,"
            r"left=3pt,right=3pt,top=3pt,bottom=3pt]",
            ("\n" + r"\par\vspace{3pt}{\color{black!30}\hrule}\vspace{3pt}" + "\n").join(blocks),
            r"\end{tcolorbox}",
            r"\end{minipage}",
        ])

    def baseline_block(org):
        out = [r"\begin{minipage}[t]{0.255\textwidth}\vspace{0pt}",
               r"\begin{tcolorbox}[enhanced,colback=white,colframe=black!45,boxrule=0.5pt,arc=4pt,"
               r"left=3pt,right=3pt,top=3pt,bottom=3pt]\footnotesize"]
        for name in BASELINES:
            m = baselines[org].get(name)
            if m is None:
                continue
            form = simplest_form(m.sympy(vg, vd), (vg, vd))
            tex = expr_tex(form, (vg, vd), 26)
            out.append(rf"{{\color{{red!75!black}}\textbf{{{name}}}}}\\[2pt]"
                       rf"{{\scriptsize\adjustbox{{max width=\linewidth}}{{$\displaystyle {tex}$}}}}\par\vspace{{6pt}}")
        out += [r"\end{tcolorbox}", r"\end{minipage}"]
        return "\n".join(out)

    def figure(orgs, label, caption):
        body = [
            "% Generated by analysis/build_paper_assets.py -- do not edit by hand.",
            r"\begin{figure*}[p]",
            r"\centering",
        ]
        for k, org in enumerate(orgs):
            if k:
                body.append(r"\par\vspace{8pt}")
            body.append(gt_block(org) + "\\hfill\n" + llmsr_block(org) + "\\hfill\n" + baseline_block(org))
        body += [
            r"\par\vspace{6pt}",
            r"\makebox[0.215\textwidth]{\footnotesize (a) Ground truth (VSED)}\hfill"
            r"\makebox[0.505\textwidth]{\footnotesize (b) LLM-SR programs and fitted forms}\hfill"
            r"\makebox[0.255\textwidth]{\footnotesize (c) Baseline SR models}",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\end{figure*}",
        ]
        return "\n".join(body) + "\n"

    def qsel(orgs):
        return "; ".join(f"{o}: {'RAG' if qwen[o]['run'].rag else 'no RAG'}" for o in orgs if o in qwen)

    cap_common = (
        r"(a) Simulated transfer curves (gray: train; blue: test ID; orange: test OOD; dashed: $V_{th0}$) and the "
        r"generating VSED model. (b) Best program of the initial run and of Qwen4-35B-A3B (100 samples, the run with "
        r"the better training score), with shortened names ($V_g=|V_{GS}|$, $V_d=|V_{DS}|$, \texttt{p}: parameters) "
        r"and, below it, the refitted form or the fitted threshold. (c) Baseline expressions simplified with SymPy. "
        r"Green: the program contains a clipped gate overdrive $\max(V_G-V_t,0)$ with a fitted threshold.")
    _write(TABS / "otft_equations.tex", figure(
        ("Org1", "Org4"), "fig:otft_equations",
        r"Discovered expressions for Org1 (top) and Org4 (bottom). " + cap_common
        + f" Qwen4 run shown: {qsel(('Org1', 'Org4'))}."))
    _write(TABS / "otft_equations_appendix.tex", figure(
        ("Org2", "Org3"), "fig:otft_equations_appendix",
        r"Discovered expressions for Org2 (top) and Org3 (bottom), in the format of "
        r"the equation figure of the paper. " + cap_common + f" Qwen4 run shown: {qsel(('Org2', 'Org3'))}."))


# ==========================================================================
# LLM x RAG comparison on the p-OTFTs (new runs)
# ==========================================================================
def _manifest(log_dir) -> dict:
    path = Path(log_dir) / "run_manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _run_minutes(man: dict) -> float:
    from datetime import datetime

    try:
        t0 = datetime.fromisoformat(man["start_time"])
        t1 = datetime.fromisoformat(man["end_time"])
    except (KeyError, ValueError):
        return float("nan")
    return (t1 - t0).total_seconds() / 60.0


def _budget_suffix(budget: int) -> str:
    return "" if budget == 100 else f"_{BUDGET_LABEL[budget].lower()}"


def build_llm_comparison(records: list[dict], budget: int = 100) -> list[list[str]]:
    """2x2 table: model x RAG, valid fraction per device, run time, median NMSE and wins."""
    comp = [run for run in OTFT_RUNS if run.model is not None and run.budget == budget]
    by_run = {run.label: {r["org"]: r for r in records if r["run"] is run} for run in comp}
    if not any(len(v) == len(ORGS) for v in by_run.values()):
        return []
    # wins: lowest OOD NMSE among the four new configurations, per device
    wins = {run.label: 0 for run in comp}
    for org in ORGS:
        cand = [(by_run[run.label][org]["OOD_NMSE"], run.label) for run in comp if org in by_run[run.label]]
        if cand:
            wins[min(cand)[1]] += 1
    lines = [
        f"% LLM x RAG comparison on the synthetic p-OTFTs (seed 7, {budget} requested samples per device).",
        "% Columns: Model & RAG & valid % Org1..Org4 & mean run time (min) & median NMSE ID & median NMSE OOD & devices with lowest OOD NMSE among the four configurations.",
        "% Generated by analysis/build_paper_assets.py",
    ]
    rows = []
    for run in comp:
        recs = by_run[run.label]
        if len(recs) != len(ORGS):
            continue
        valid = [100.0 * recs[o]["n_valid"] / recs[o]["n_total"] for o in ORGS]
        mins = [_run_minutes(_manifest(recs[o]["log_dir"])) for o in ORGS]
        rows.append([run.model, "yes" if run.rag else "no"]
                    + [f"{v:.0f}" for v in valid]
                    + [f"{np.nanmean(mins):.0f}",
                       _fmt3(float(np.median([recs[o]["ID_NMSE"] for o in ORGS]))),
                       _fmt3(float(np.median([recs[o]["OOD_NMSE"] for o in ORGS]))),
                       f"{wins[run.label]}/4"])
    for r in rows:
        lines.append(" & ".join(r) + r" \\")
    _write(TABS / f"tab_llm_comparison{_budget_suffix(budget)}.tex", "\n".join(lines) + "\n")
    return rows


def write_llm_comparison_all(rows_by_budget: dict) -> None:
    """One table with a budget column (100 / 1K / 10K); wins counted within each budget."""
    lines = ["% LLM x RAG x budget comparison on the synthetic p-OTFTs (seed 7).",
             "% Columns: Budget & Model & RAG & valid % Org1..Org4 & mean run time (min) & median NMSE ID & median NMSE OOD & wins within the budget.",
             "% Generated by analysis/build_paper_assets.py"]
    first = True
    for budget, rows in rows_by_budget.items():
        if not rows:
            continue
        if not first:
            lines.append(r"\midrule")
        first = False
        lab = BUDGET_LABEL.get(budget) or str(budget)
        for i, r in enumerate(rows):
            cell = rf"\multirow{{{len(rows)}}}{{*}}{{{lab}}}" if i == 0 else ""
            lines.append(" & ".join([cell] + r) + r" \\")
    _write(TABS / "tab_llm_comparison_all.tex", "\n".join(lines) + "\n")


def build_llm_convergence(records: list[dict], data: dict, budget: int = 100) -> None:
    """Best-so-far train NMSE per device for the four new configurations (+ original run)."""
    styles = {
        ("Mistral-7B", False): dict(color="#e8512a", ls="--"),
        ("Mistral-7B", True): dict(color="#e8512a", ls="-"),
        ("Qwen4-35B-A3B", False): dict(color="#1f6fd1", ls="--"),
        ("Qwen4-35B-A3B", True): dict(color="#1f6fd1", ls="-"),
    }
    sel = [r for r in records
           if (r["run"].model is not None and r["run"].budget == budget) or r["run"].in_figures]
    if not any(r["run"].model is not None for r in sel):
        return
    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH, 2.2), sharey=True)
    for ax, org in zip(axes, ORGS):
        var_y = float(np.var(data[org].y["train"]))
        for r in sel:
            if r["org"] != org or r["log_dir"] in (None, "None"):
                continue
            run = r["run"]
            samples = E.load_samples(r["log_dir"])
            idx, best = E.best_so_far(samples)
            ok = np.isfinite(best)
            if run.model is None:
                st, lab = dict(color="0.55", ls=":"), "initial run"
            else:
                st = styles[(run.model, run.rag)]
                lab = f"{run.model}, {'RAG' if run.rag else 'no RAG'}"
            ax.plot(idx[ok], best[ok] / var_y, drawstyle="steps-post", lw=1.0, label=lab, **st)
        ax.set_yscale("log")
        ax.set_xlim(0, budget)
        ax.set_title(org)
        ax.set_xlabel("Sample index")
    axes[0].set_ylabel("Best-so-far train NMSE")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.6)
    fig.subplots_adjust(top=0.78)
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0))
    _save(fig, f"fig_llm_convergence{_budget_suffix(budget)}.pdf")


def _tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%")


PARAM_LABEL = {"Mistral-7B": "7.2B dense", "Qwen4-35B-A3B": "35B MoE (3B act.)"}
MODEL_TEX = {"Mistral-7B": "Mistral-7B-Instruct-v0.3", "Qwen4-35B-A3B": "Qwen4-35B-A3B"}


def build_run_config() -> None:
    """Table of models, sampling settings and hardware, from run_manifest.json (new runs)."""
    lines = [
        "% Run configuration. New runs: values read from run_manifest.json (llama.cpp /props and /v1/models, host probe).",
        "% Columns: runs & model & params & quant. (GGUF size) & T & top-p & top-k & max tok. & ctx/slot & GPU",
        "% Generated by analysis/build_paper_assets.py",
        # Prior runs (provenance survey of the operator, Relatorio.MD): model and GPU inferred from the
        # shell history and the Hugging Face cache; sampling values are the server defaults (client sends null).
        r"Benchmarks & Mistral-7B-Instruct-v0.3 & 7.2B dense & 4-bit (BnB) & 0.8$^\ast$ & 0.9$^\ast$ & 30$^\ast$ & 512 & -- & RTX 5070 12~GB \\",
    ]
    seen = set()
    for run in OTFT_RUNS:
        if run.model is None or run.model in seen:
            continue
        man = {}
        for org in ORGS:
            man = _manifest(run.logs[org])
            if man:
                break
        if not man:
            continue
        seen.add(run.model)
        srv = man.get("llm_server", {})
        meta = (srv.get("models", {}).get("data") or [{}])[0].get("meta", {})
        cfg = man.get("config", {})
        dflt = srv.get("server_default_params", {})
        gpu = (man.get("host", {}).get("gpus") or [{}])[0]
        quant = _tex_escape(meta.get("ftype", "n/r").split(" - ")[0])
        size_gb = meta.get("size", 0) / 1e9
        mem = int(round(int(str(gpu.get("memory_total", "0")).split()[0]) / 1024))
        lines.append(
            f"p-OTFT, 100/1K & {MODEL_TEX.get(run.model, run.model)} & {PARAM_LABEL.get(run.model, 'n/r')} & "
            f"{quant} ({size_gb:.1f}~GB) & {cfg.get('temperature')} & {cfg.get('top_p')} & "
            f"{dflt.get('top_k', 'n/r')} & {cfg.get('max_tokens')} & {srv.get('n_ctx', 'n/r')} & "
            f"{gpu.get('name', 'n/r').replace('NVIDIA GeForce ', '')} {mem}~GB \\\\")
    _write(TABS / "tab_run_config.tex", "\n".join(lines) + "\n")


# ==========================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all-benchmark-runs", action="store_true",
                    help="also re-evaluate every benchmark run (audit CSV in results/paper_assets/csv/)")
    ap.add_argument("--skip-osc1", action="store_true", help="skip the (slower) Oscillation 1 refits")
    ap.add_argument("--out-dir", type=Path, default=OUT_DEFAULT,
                    help="output folder (default: %(default)s); a LaTeX project with tabs/ and "
                         "images/results/ is also accepted")
    args = ap.parse_args()
    global TABS, FIGS
    out = args.out_dir.resolve()
    if (out / "tabs").is_dir():
        TABS, FIGS = out / "tabs", out / "images" / "results"
    else:
        TABS, FIGS = out / "tables", out / "figures"
    TABS.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore")
    FIGS.mkdir(parents=True, exist_ok=True)

    data = {org: load_org(org) for org in ORGS}
    records = evaluate_otft_runs(data)
    baselines = load_baseline_models()
    tables = build_otft_tables(records, baselines, data)
    build_otft_fit(records, data)
    build_distribution(records, tables, data)
    build_equation_figures(records, baselines, data)
    if not args.skip_osc1:
        osc1 = build_osc1()
        build_convergence(osc1, records, data)
    comp_rows = {}
    for budget in (100, 1000, 10000):
        comp_rows[budget] = build_llm_comparison(records, budget)
        build_llm_convergence(records, data, budget)
    write_llm_comparison_all(comp_rows)
    build_run_config()
    if args.all_benchmark_runs:
        summarize_benchmark_runs()
    elif (AUDIT / "benchmark_local_runs.csv").is_file():
        import pandas as pd
        build_benchmark_table(pd.read_csv(AUDIT / "benchmark_local_runs.csv"))


if __name__ == "__main__":
    main()
