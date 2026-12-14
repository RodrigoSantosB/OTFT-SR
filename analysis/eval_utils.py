"""Shared evaluation helpers for the paper assets (tables and figures).

Everything here works offline from logged artifacts; no LLM is called.

* LLM-SR logs: ``<log_dir>/samples/samples_*.json`` with keys ``sample_order``,
  ``function`` (Python source of ``def equation(...)``) and ``score``
  (= -MSE on the training split, or ``None`` for invalid programs).
* Refit protocol (same as ``analysis/notebooks/tabela1_resultados_experimentos.ipynb``):
  execute the program, minimise the training MSE with SciPy BFGS starting from a
  vector of ones, and report NMSE = MSE / Var(y) on each split.
* Baseline expressions of the p-OTFT runs (``selected_equations.txt``):
  PySR uses infix notation with ``VGS_abs_V``/``VDS_abs_V``; gplearn uses prefix
  notation with ``X0``/``X1`` and protected ``div`` (|den| <= 0.001 -> 1); DEAP
  uses prefix notation with the column names and protected ``pdiv``
  (|den| <= 1e-12 -> 1).

The logged programs are executed with ``exec``; only run this on trusted logs.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import re
import signal
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ANALYSIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = ANALYSIS_DIR.parent
BENCH_DATA = REPO_ROOT / "data" / "benchmarks"
OTFT_DATA = REPO_ROOT / "data" / "otft"
RUNS_ROOT = REPO_ROOT / "runs"   # compact run summaries (versioned)
LOGS_ROOT = REPO_ROOT / "logs"   # raw run logs, extracted from the Zenodo archives (optional)


def run_dir(rel: str | Path) -> Path:
    """Directory of a run given its path relative to ``runs/``.

    The raw log in ``logs/`` is used when it has been downloaded; otherwise the
    compact summary in ``runs/``. Both give the same tables and figures.
    """
    raw = LOGS_ROOT / rel
    return raw if (raw / "samples").is_dir() else RUNS_ROOT / rel


def has_samples(log_dir: str | Path) -> bool:
    d = Path(log_dir)
    return (d / "samples").is_dir() or (d / "samples.csv").is_file()

OTFT_FEATURES = ("VGS_abs_V", "VDS_abs_V")
OTFT_TARGET = "log10_ID_abs_A"
SPLITS = ("train", "test_id", "test_ood")


# --------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------
class EvalTimeout(Exception):
    pass


@contextlib.contextmanager
def time_limit(seconds: float | None):
    """SIGALRM-based time limit (main thread, POSIX only); no-op otherwise."""
    if not seconds or not hasattr(signal, "SIGALRM"):
        yield
        return

    def _handler(signum, frame):  # pragma: no cover - timing dependent
        raise EvalTimeout(f"timed out after {seconds}s")

    try:
        old = signal.signal(signal.SIGALRM, _handler)
    except ValueError:  # not in main thread
        yield
        return
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def nmse(y: np.ndarray, yhat: np.ndarray) -> float:
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    var = float(np.var(y))
    if yhat.shape != y.shape or not np.all(np.isfinite(yhat)) or var <= 0:
        return float("nan")
    return float(np.mean((yhat - y) ** 2) / var)


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    if yhat.shape != y.shape or not np.all(np.isfinite(yhat)):
        return float("nan")
    return float(np.sqrt(np.mean((yhat - y) ** 2)))


# --------------------------------------------------------------------------
# LLM-SR sample logs
# --------------------------------------------------------------------------
@dataclass
class Sample:
    order: int
    function: str
    score: float | None  # None/NaN when the program was invalid

    @property
    def valid(self) -> bool:
        # score = -MSE, so a positive score is impossible for a real-valued
        # program. It happens when the program returns complex numbers: the
        # specs compute float(np.mean((pred - y)**2)), which drops the imaginary
        # part, so Re((a+bi)^2) = a^2 - b^2 can be negative. Such samples are
        # exploits of the scorer, not fits, and are treated as invalid.
        return (self.score is not None and np.isfinite(self.score)
                and self.score <= 0)

    @property
    def score_exploit(self) -> bool:
        return self.score is not None and np.isfinite(self.score) and self.score > 0


def _load_summary(log_dir: Path) -> list[Sample]:
    """Compact run summary: ``samples.csv`` (scores) + ``best_program.py``.

    Only the best program is stored, so the source is attached to the first
    sample with the highest valid score, which is the one ``best_sample`` picks.
    """
    df = pd.read_csv(log_dir / "samples.csv")
    out = [Sample(int(o), "", None if pd.isna(s) else float(s))
           for o, s in zip(df["sample_order"], df["score"])]
    out.sort(key=lambda s: s.order)
    valid = [s for s in out if s.valid]
    if valid:
        best = max(valid, key=lambda s: s.score)
        best.function = (log_dir / "best_program.py").read_text(encoding="utf-8")
    return out


def load_samples(log_dir: str | Path) -> list[Sample]:
    """Read every ``samples_*.json`` of a run (or its compact summary), sorted by ``sample_order``."""
    out: list[Sample] = []
    if not (Path(log_dir) / "samples").is_dir() and (Path(log_dir) / "samples.csv").is_file():
        return _load_summary(Path(log_dir))
    sample_dir = Path(log_dir) / "samples"
    for path in sample_dir.glob("samples_*.json"):
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        score = item.get("score")
        try:
            score = float(score) if score is not None else None
        except (TypeError, ValueError):
            score = None
        order = item.get("sample_order")
        if order is None:
            order = int(re.findall(r"\d+", path.stem)[-1])
        out.append(Sample(int(order), item.get("function") or "", score))
    out.sort(key=lambda s: s.order)
    return out


def valid_count(samples: Sequence[Sample]) -> tuple[int, int]:
    return sum(s.valid for s in samples), len(samples)


def best_sample(samples: Sequence[Sample]) -> Sample:
    valid = [s for s in samples if s.valid and s.function]
    if not valid:
        raise ValueError("no valid sample in run")
    return max(valid, key=lambda s: s.score)


def best_so_far(samples: Sequence[Sample]) -> tuple[np.ndarray, np.ndarray]:
    """Return (sample index, best-so-far training MSE) over all samples."""
    idx, best, cur = [], [], np.inf
    for i, s in enumerate(samples):
        if s.valid:
            cur = min(cur, -s.score)
        idx.append(i)
        best.append(cur)
    return np.asarray(idx), np.asarray(best, float)


# --------------------------------------------------------------------------
# Executing and refitting a program
# --------------------------------------------------------------------------
def compile_equation(source: str) -> Callable:
    namespace: dict = {"np": np, "numpy": np}
    exec("import numpy as np\nimport math\n" + source, namespace)
    func = namespace.get("equation")
    if not callable(func):
        raise ValueError("source defines no callable 'equation'")
    return func


def input_names(func: Callable) -> list[str]:
    return [n for n in inspect.signature(func).parameters if n not in ("params", "parameters")]


def predict(func: Callable, X: np.ndarray, params: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = func(*(X[:, i].copy() for i in range(X.shape[1])), np.asarray(params, float))
    out = np.asarray(out, dtype=float)
    if out.ndim == 0:
        out = np.full(X.shape[0], float(out))
    return out.reshape(-1)


@dataclass
class FitResult:
    params: np.ndarray
    train_mse: float
    success: bool
    message: str = ""


def fit_bfgs(func: Callable, X: np.ndarray, y: np.ndarray, n_params: int = 10,
             timeout: float | None = 120.0, n_starts: int = 1, seed: int = 0,
             target_loss: float | None = None) -> FitResult:
    """BFGS on the training MSE from ``np.ones(n_params)`` (LLM-SR's evaluate).

    With ``n_starts > 1`` the fit is repeated from ``n_starts - 1`` additional seeded random
    starts (normal, scales 1, 3 and 10 in turn). Without ``target_loss`` the lowest training loss
    is kept. With ``target_loss`` (the training MSE logged by the run, i.e. -score) the fit whose
    loss is closest to it in log scale is kept, so the refit recovers the run's own solution rather
    than re-optimizing it; the start from ones is tried first and kept when within 1%.
    """
    y = np.asarray(y, float)

    def loss(p):
        try:
            pred = predict(func, X, p)
        except Exception:
            return 1e100
        if pred.shape != y.shape or not np.all(np.isfinite(pred)):
            return 1e100
        return float(np.mean((pred - y) ** 2))

    rng = np.random.default_rng(seed)
    starts = [np.ones(n_params)] + [rng.normal(0.0, (1.0, 3.0, 10.0)[k % 3], n_params)
                                    for k in range(1, n_starts)]
    def dist(r):
        if target_loss is None or not (target_loss > 0 and np.isfinite(r.fun) and r.fun > 0):
            return r.fun
        return abs(np.log(r.fun) - np.log(target_loss))

    res = None
    with time_limit(timeout), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for x0 in starts:
            r = minimize(loss, x0, method="BFGS")
            if res is None or dist(r) < dist(res):
                res = r
            if target_loss is not None and dist(res) < np.log(1.01):
                break
    return FitResult(np.asarray(res.x, float), float(res.fun), bool(res.success), str(res.message))


# --------------------------------------------------------------------------
# Data readers
# --------------------------------------------------------------------------
def read_benchmark_split(problem: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    """LLM-SR benchmark CSV: numeric columns, the last one is the target."""
    df = pd.read_csv(BENCH_DATA / problem / f"{split}.csv")
    arr = df.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    return arr[:, :-1], arr[:, -1]


OTFT_DATA_DIRS = {f"Org{i}": f"synthetic_org{i}" for i in range(1, 5)}


def read_otft_split(org: str, split: str) -> pd.DataFrame:
    return pd.read_csv(OTFT_DATA / OTFT_DATA_DIRS[org] / f"{split}.csv")


def otft_xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return df[list(OTFT_FEATURES)].to_numpy(float), df[OTFT_TARGET].to_numpy(float)


# --------------------------------------------------------------------------
# Benchmark (oscillator, ...) run evaluation -- notebook procedure
# --------------------------------------------------------------------------
BENCH_N_STARTS = 60


def evaluate_benchmark_run(problem: str, log_dir: str | Path, n_params: int = 10,
                           timeout: float | None = 900.0, n_starts: int = BENCH_N_STARTS) -> dict:
    samples = load_samples(log_dir)
    n_valid, n_total = valid_count(samples)
    best = best_sample(samples)
    func = compile_equation(best.function)
    Xtr, ytr = read_benchmark_split(problem, "train")
    fit = fit_bfgs(func, Xtr, ytr, n_params, timeout=timeout, n_starts=n_starts,
                   target_loss=-best.score)
    out = {"run": Path(log_dir).name, "problem": problem, "n_valid": n_valid,
           "n_total": n_total, "best_score": best.score, "best_order": best.order,
           "best_function": best.function, "params": fit.params,
           "train_nmse": nmse(ytr, predict(func, Xtr, fit.params)),
           "logged_train_nmse": -best.score / float(np.var(ytr))}
    for split, key in (("test_id", "ID"), ("test_ood", "OOD")):
        X, y = read_benchmark_split(problem, split)
        out[f"{key}_NMSE"] = nmse(y, predict(func, X, fit.params))
    return out


# --------------------------------------------------------------------------
# p-OTFT run evaluation
# --------------------------------------------------------------------------
def evaluate_otft_run(org: str, log_dir: str | Path, n_params: int = 12,
                      timeout: float | None = 120.0, params: Sequence[float] | None = None,
                      source: str | None = None) -> dict:
    """Best logged program (max score) refitted by BFGS from ones on train.

    ``params``/``source`` override the refit/selection (used to reproduce the
    archived results that stored their refitted vector).
    Returns NMSE/RMSE on ID and OOD, valid fraction, program and parameters.
    """
    samples = load_samples(log_dir) if log_dir is not None and has_samples(log_dir) else []
    n_valid, n_total = valid_count(samples) if samples else (0, 0)
    if source is None:
        best = best_sample(samples)
        source, best_score, best_order = best.function, best.score, best.order
    else:
        best_score, best_order = None, None
    func = compile_equation(source)
    Xtr, ytr = otft_xy(read_otft_split(org, "train"))
    if params is None:
        fit = fit_bfgs(func, Xtr, ytr, n_params, timeout=timeout, n_starts=60,
                       target_loss=(-best_score if best_score is not None else None))
        params = fit.params
    params = np.asarray(params, float)
    out = {"org": org, "log_dir": str(log_dir), "n_valid": n_valid, "n_total": n_total,
           "valid_fraction": (n_valid / n_total) if n_total else float("nan"),
           "best_score": best_score, "best_order": best_order, "best_function": source,
           "params": params, "func": func}
    for split, key in (("train", "train"), ("test_id", "ID"), ("test_ood", "OOD")):
        X, y = otft_xy(read_otft_split(org, split))
        yhat = predict(func, X, params)
        out[f"{key}_NMSE"] = nmse(y, yhat)
        out[f"{key}_RMSE"] = rmse(y, yhat)
    return out


# --------------------------------------------------------------------------
# Baseline expression parsers
# --------------------------------------------------------------------------
_TOKEN = re.compile(r"\s*([A-Za-z_][A-Za-z_0-9]*|[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?|\(|\)|,)")


def parse_prefix(expr: str):
    """Parse ``f(a, g(b, c))`` prefix notation into nested tuples ``('f', a, ...)``.

    Leaves are floats or variable-name strings.
    """
    tokens = [t for t in _TOKEN.findall(expr) if t]
    pos = 0

    def node():
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        if pos < len(tokens) and tokens[pos] == "(":
            pos += 1
            args = []
            while True:
                args.append(node())
                if tokens[pos] == ",":
                    pos += 1
                    continue
                if tokens[pos] == ")":
                    pos += 1
                    break
                raise ValueError(f"unexpected token {tokens[pos]!r}")
            return (tok, *args)
        try:
            return float(tok)
        except ValueError:
            return tok

    tree = node()
    if pos != len(tokens):
        raise ValueError("trailing tokens in expression")
    return tree


_DIV_EPS = {"div": 1e-3, "pdiv": 1e-12}  # gplearn / DEAP protected division


def eval_prefix(tree, env: dict[str, np.ndarray]) -> np.ndarray:
    if isinstance(tree, float):
        return np.asarray(tree)
    if isinstance(tree, str):
        return np.asarray(env[tree], float)
    op, *args = tree
    vals = [eval_prefix(a, env) for a in args]
    if op == "add":
        return vals[0] + vals[1]
    if op == "sub":
        return vals[0] - vals[1]
    if op == "mul":
        return vals[0] * vals[1]
    if op in _DIV_EPS:
        a, b = np.broadcast_arrays(vals[0], vals[1])
        ok = np.abs(b) > _DIV_EPS[op]
        with np.errstate(all="ignore"):
            return np.where(ok, a / np.where(ok, b, 1.0), 1.0)
    if op == "neg":
        return -vals[0]
    raise ValueError(f"unknown operator {op!r}")


def prefix_to_sympy(tree, symbols: dict):
    """Symbolic form; protected division is written as plain division and
    ``x/x`` style sub-trees simplify to 1 (identical to the protected value)."""
    import sympy as sp

    if isinstance(tree, float):
        return sp.Float(tree)
    if isinstance(tree, str):
        return symbols[tree]
    op, *args = tree
    a = [prefix_to_sympy(t, symbols) for t in args]
    if op == "add":
        return a[0] + a[1]
    if op == "sub":
        return a[0] - a[1]
    if op == "mul":
        return a[0] * a[1]
    if op in _DIV_EPS:
        if a[1] == 0:  # protected division by an identically zero sub-tree
            return sp.Integer(1)
        return a[0] / a[1]
    if op == "neg":
        return -a[0]
    raise ValueError(op)


def parse_selected_equations(path: str | Path) -> dict[str, str]:
    """Split ``selected_equations.txt`` into {'LLM-SR', 'PySR', 'gplearn', 'DEAP'}."""
    text = Path(path).read_text(encoding="utf-8")
    sections: dict[str, str] = {}
    current = None
    buf: list[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            if current:
                sections[current] = "\n".join(buf).strip()
            title = line[3:].strip()
            current = "LLM-SR" if "LLM-SR" in title else title
            buf = []
        else:
            buf.append(line)
    if current:
        sections[current] = "\n".join(buf).strip()
    return sections


@dataclass
class BaselineModel:
    name: str
    expression: str
    kind: str  # 'infix' (PySR) or 'prefix' (gplearn/DEAP)
    varmap: dict = field(default_factory=dict)

    def predict(self, X: np.ndarray) -> np.ndarray:
        env = {OTFT_FEATURES[0]: X[:, 0], OTFT_FEATURES[1]: X[:, 1],
               "X0": X[:, 0], "X1": X[:, 1]}
        if self.kind == "infix":
            with np.errstate(all="ignore"):
                val = eval(self.expression, {"__builtins__": {}, "np": np}, env)  # noqa: S307
        else:
            val = eval_prefix(parse_prefix(self.expression), env)
        val = np.asarray(val, float)
        if val.ndim == 0 or val.size == 1:
            val = np.full(X.shape[0], float(val))
        return val.reshape(-1)

    def sympy(self, vg, vd):
        import sympy as sp

        symbols = {OTFT_FEATURES[0]: vg, OTFT_FEATURES[1]: vd, "X0": vg, "X1": vd}
        if self.kind == "infix":
            return sp.sympify(self.expression, locals=symbols)
        return prefix_to_sympy(parse_prefix(self.expression), symbols)


def load_baselines(sections: dict[str, str]) -> dict[str, BaselineModel]:
    out = {}
    if sections.get("PySR"):
        out["PySR"] = BaselineModel("PySR", sections["PySR"], "infix")
    for name in ("gplearn", "DEAP"):
        if sections.get(name):
            out[name] = BaselineModel(name, sections[name], "prefix")
    return out


# --------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------
def fmt_sci_tex(value: float, digits: int = 3) -> str:
    """Scientific notation with a fixed mantissa: ``$m.mm\\times10^{e}$`` (``digits`` s.f.).

    Every value, including those between 1e-3 and 1e3, uses the same form so
    that a column never mixes plain decimals and powers of ten.
    """
    if value is None or not np.isfinite(value):
        return "--"
    if value == 0:
        return f"${0:.{digits - 1}f}$"
    mant, exp = f"{value:.{digits - 1}e}".split("e")
    return f"${mant}\\times10^{{{int(exp)}}}$"
