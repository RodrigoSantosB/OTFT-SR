"""Per-curve OOD error of the initial LLM-SR run and the baselines (Supplementary Material, Sec. S4).

Reads ``results/otft/<Org>/metrics_by_curve.csv`` (RMSE of log10|I_D| per curve, written by
the analysis notebooks) and plots, for each device, the RMSE of every OOD curve against its
fixed bias: output curves (fixed |V_GS|) as squares with solid lines, transfer curves
(fixed |V_DS|) as open circles with dotted lines.

Usage (from the repository root):  python analysis/plot_ood_bias.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_paper_assets as B  # noqa: E402  (shared style, paths)

METHODS = {  # column value -> (label, color)
    "Equação candidata LLM-SR": ("LLM-SR", "#1f6fd1"),
    "PySR": ("PySR", "#f07c2d"),
    "gplearn": ("gplearn", "#2bb29a"),
    "DEAP": ("DEAP", "#555555"),
}
OOD_SPLIT = "teste_extrapolacao"


def main() -> None:
    fig, axes = plt.subplots(1, 4, figsize=(B.TEXTWIDTH, 1.75))
    for ax, org in zip(axes, B.ORGS):
        df = pd.read_csv(B.OTFT_RESULTS / org / "metrics_by_curve.csv")
        df = df[df["conjunto"] == OOD_SPLIT]
        for method, (label, color) in METHODS.items():
            for family, style in (("output", dict(marker="s", ls="-", mfc=color)),
                                  ("transfer", dict(marker="o", ls=":", mfc="none"))):
                sub = df[(df["método"] == method) & (df["família"] == family)].sort_values("tensão_fixa_V")
                if sub.empty:
                    continue
                ax.plot(sub["tensão_fixa_V"], sub["RMSE_log10"], color=color, lw=0.9, ms=3, **style)
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(org)
        ax.set_xlabel(r"Fixed bias $|V|$ (V)")
    axes[0].set_ylabel("OOD RMSE (decades)")
    handles = [Line2D([], [], color=c, lw=1.2, label=lab) for lab, c in METHODS.values()]
    handles += [Line2D([], [], color="k", marker="s", ls="-", ms=3, label=r"output ($V_{GS}$ fixed)"),
                Line2D([], [], color="k", marker="o", mfc="none", ls=":", ms=3, label=r"transfer ($V_{DS}$ fixed)")]
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=0.6)
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False)
    B.FIGS.mkdir(parents=True, exist_ok=True)
    out = B.FIGS / "fig_ood_bias.pdf"
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
