"""Export compact summaries of the LLM-SR runs reported in the paper.

The raw logs (one JSON per sampled program, prompts and responses, server and
TensorBoard logs) are archived on Zenodo (see docs/DATA.md). This script turns
a raw run directory into the compact form kept in ``runs/``, which is enough to
regenerate every table and figure:

    samples.csv        sample_order, score, sample_time, evaluate_time
                       (score = -MSE on the training split; empty = invalid)
    best_program.py    source of the highest-scoring valid program
    run_manifest.json  run provenance (paths made relative), when the run has one
    rag_sources.json   retrieved passages, for RAG runs
    llm_usage.csv      per-request latency and token counts, for runs logged
                       through the OpenAI-compatible backend

Usage (after extracting the Zenodo archives into ``logs/``):

    python analysis/export_run_summaries.py --raw-root logs --out-root runs
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as E  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

# Absolute prefixes of the machines where the runs were made, replaced in the
# exported manifests so that they hold no user-specific paths.
PATH_PREFIXES = (
    ("/home/rodrigo/Desktop/Projeto Cleber/LLM-SR/", ""),
    ("/home/rodrigo/Desktop/Projeto Cleber/OTFT-SR/", ""),
    ("/home/rodrigo/Desktop/Projeto Cleber/", ""),
    ("/home/ymws/Documentos/llm-sr/", ""),
    ("/home/rodrigo/", "~/"),
    ("/home/ymws/", "~/"),
)


def _relativize(obj):
    if isinstance(obj, str):
        for old, new in PATH_PREFIXES:
            obj = obj.replace(old, new)
        return obj
    if isinstance(obj, list):
        return [_relativize(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _relativize(v) for k, v in obj.items()}
    return obj


def _fmt(v) -> str:
    if v is None:
        return ""
    v = float(v)
    return repr(v) if math.isfinite(v) else str(v)


def export_run(raw: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in (raw / "samples").glob("samples_*.json"):
        item = json.loads(path.read_text(encoding="utf-8"))
        rows.append(item)
    samples = E.load_samples(raw)
    timing = {int(r.get("sample_order", -1)): r for r in rows}
    with open(out / "samples.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_order", "score", "sample_time", "evaluate_time"])
        for s in samples:
            r = timing.get(s.order, {})
            w.writerow([s.order, _fmt(s.score), _fmt(r.get("sample_time")), _fmt(r.get("evaluate_time"))])
    best = E.best_sample(samples)
    (out / "best_program.py").write_text(best.function, encoding="utf-8")
    for name in ("run_manifest.json", "rag_sources.json"):
        src = raw / name
        if src.is_file():
            data = _relativize(json.loads(src.read_text(encoding="utf-8")))
            (out / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    calls_path = raw / "llm_calls.jsonl"
    if calls_path.is_file():
        with open(out / "llm_usage.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["request_index", "attempt", "finish_reason", "latency_s", "prompt_tokens",
                        "completion_tokens", "prompt_tokens_per_s", "generated_tokens_per_s"])
            for line in calls_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                c = json.loads(line)
                u, t = c.get("usage") or {}, c.get("timings") or {}
                w.writerow([c.get("request_index"), c.get("attempt"), c.get("finish_reason"),
                            c.get("latency_s"), u.get("prompt_tokens"), u.get("completion_tokens"),
                            t.get("prompt_per_second"), t.get("predicted_per_second")])
    n_valid, n_total = E.valid_count(samples)
    return {"run": out.name, "n_total": n_total, "n_valid": n_valid, "best_order": best.order}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", type=Path, default=REPO_ROOT / "logs",
                    help="folder with the raw run directories (layout of runs/)")
    ap.add_argument("--out-root", type=Path, default=REPO_ROOT / "runs")
    args = ap.parse_args()
    raw_dirs = sorted(Path(root) for root, dirs, _ in os.walk(args.raw_root, followlinks=True)
                      if "samples" in dirs)
    for raw in raw_dirs:
        rel = raw.relative_to(args.raw_root)
        info = export_run(raw, args.out_root / rel)
        print(f"{rel}: {info['n_valid']}/{info['n_total']} valid, best sample {info['best_order']}")


if __name__ == "__main__":
    main()
