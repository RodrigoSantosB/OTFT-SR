"""Physical-consistency and cost figures for the p-OTFT runs.

Writes two CSVs to results/paper_assets/csv/:

* otft_monotonicity.csv: for every LLM-SR run and baseline of
  build_paper_assets, the share of steps on a 200 x 60 grid over each
  device's |V_GS| x |V_DS| range (all splits) on which the predicted
  log10|I_D| decreases as |V_GS| increases.
* otft_run_cost.csv: per controlled run (100 and 1K samples), wall time,
  request count, prompt and completion tokens, median generation speed,
  and the share of wall time spent in program evaluation.

Run from the repository root:  python analysis/otft_consistency_cost.py
"""
from __future__ import annotations

import glob
import json
import statistics as st
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_paper_assets as B  # noqa: E402
import eval_utils as E  # noqa: E402

OUT = B.AUDIT
N_VG, N_VD = 200, 60


def decreasing_share(f, X_all: np.ndarray) -> float:
    vg = np.linspace(X_all[:, 0].min(), X_all[:, 0].max(), N_VG)
    vd = np.linspace(X_all[:, 1].min(), X_all[:, 1].max(), N_VD)
    G, D = np.meshgrid(vg, vd)
    y = np.asarray(f(np.column_stack([G.ravel(), D.ravel()])), float).reshape(G.shape)
    return float(np.mean(np.diff(y, axis=1) < -1e-9))


def monotonicity() -> pd.DataFrame:
    data = {o: B.load_org(o) for o in B.ORGS}
    rows = []
    for r in B.evaluate_otft_runs(data):
        X_all = np.vstack([data[r["org"]].X[s] for s in E.SPLITS])
        f = lambda X, r=r: E.predict(r["func"], X, r["params"])  # noqa: E731
        rows.append({"method": r["run"].label, "org": r["org"], "decreasing_share": decreasing_share(f, X_all)})
    for org, models in B.load_baseline_models().items():
        X_all = np.vstack([data[org].X[s] for s in E.SPLITS])
        for name, m in models.items():
            rows.append({"method": name, "org": org, "decreasing_share": decreasing_share(m.predict, X_all)})
    return pd.DataFrame(rows)


def run_cost() -> pd.DataFrame:
    rows = []
    for budget, sub in (("100", "budget100"), ("1K", "budget1k")):
        for d in sorted((E.RUNS_ROOT / "otft" / sub).iterdir()):
            raw = E.run_dir(f"otft/{sub}/{d.name}")
            m = json.loads((raw / "run_manifest.json").read_text())
            wall = (datetime.fromisoformat(m["end_time"]) - datetime.fromisoformat(m["start_time"])).total_seconds()
            if (raw / "llm_calls.jsonl").is_file():
                calls = [json.loads(line) for line in (raw / "llm_calls.jsonl").read_text().splitlines() if line.strip()]
                usage = pd.DataFrame({
                    "prompt_tokens": [c.get("usage", {}).get("prompt_tokens", 0) for c in calls],
                    "completion_tokens": [c.get("usage", {}).get("completion_tokens", 0) for c in calls],
                    "generated_tokens_per_s": [c.get("timings", {}).get("predicted_per_second") for c in calls]})
                ev = [json.loads(f.read_text()).get("evaluate_time") or 0.0 for f in (raw / "samples").glob("*.json")]
            else:
                usage = pd.read_csv(raw / "llm_usage.csv")
                ev = pd.read_csv(raw / "samples.csv")["evaluate_time"].fillna(0.0).tolist()
            gen = usage["generated_tokens_per_s"].dropna()
            gen = gen[gen > 0]
            rows.append({
                "budget": budget, "run": d.name, "wall_min": wall / 60, "requests": len(usage),
                "prompt_tokens": int(usage["prompt_tokens"].fillna(0).sum()),
                "completion_tokens": int(usage["completion_tokens"].fillna(0).sum()),
                "median_gen_tok_s": float(st.median(gen)) if len(gen) else float("nan"),
                "eval_share": sum(ev) / wall,
                "gpu": "; ".join(g["name"] for g in m["host"].get("gpus", [])),
            })
    return pd.DataFrame(rows)


def main() -> None:
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    cost = run_cost()
    cost.to_csv(OUT / "otft_run_cost.csv", index=False)
    print(f"total wall time: {cost['wall_min'].sum() / 60:.1f} h over {len(cost)} runs")
    mono = monotonicity()
    mono.to_csv(OUT / "otft_monotonicity.csv", index=False)
    print(mono.groupby("method", sort=False)["decreasing_share"].agg(["min", "median", "max"]).mul(100).round(1))


if __name__ == "__main__":
    main()
