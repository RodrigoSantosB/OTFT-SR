"""Run provenance: a ``run_manifest.json`` describing how a log directory was produced.

``write_run_manifest`` is called once at the start of a run; ``finalize_run_manifest``
adds the end time and sample counts. Every probe is best effort: a missing tool
(nvidia-smi, git) or an unreachable LLM server is recorded, never raised.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import glob
import json
import math
import os
import platform
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable

MANIFEST_NAME = "run_manifest.json"


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _run(cmd: list[str], cwd: str | Path | None = None, timeout: int = 10) -> str | None:
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_info(repo: str | Path) -> dict[str, Any]:
    repo = Path(repo)
    commit = _run(["git", "rev-parse", "HEAD"], cwd=repo)
    if commit is None:
        return {"path": str(repo), "commit": None}
    status = _run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo)
    return {
        "path": str(repo),
        "commit": commit,
        "dirty": bool(status) if status is not None else None,
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo),
    }


def _cpu_model() -> str | None:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _ram_gb() -> float | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1024 ** 2, 2)
    except (OSError, ValueError):
        pass
    return None


def _gpus() -> list[dict[str, str]] | None:
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader"])
    if not out:
        return None
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            gpus.append({"name": parts[0], "memory_total": parts[1], "driver_version": parts[2]})
    return gpus


def _get_json(url: str, timeout: float = 5.0) -> Any:
    import requests

    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except Exception as exc:  # noqa: BLE001 - provenance must never fail the run
        return {"error": f"{type(exc).__name__}: {exc}"}


def llm_server_info(base_url: str) -> dict[str, Any]:
    """Query an OpenAI-compatible (llama.cpp) server for model / context information."""
    base_url = base_url.rstrip("/")
    root = base_url[:-3] if base_url.endswith("/v1") else base_url
    props = _get_json(f"{root}/props")
    models = _get_json(f"{base_url}/models")
    info: dict[str, Any] = {"base_url": base_url, "models": models}
    if isinstance(props, dict) and "error" not in props:
        settings = props.get("default_generation_settings") or {}
        model_path = props.get("model_path")
        info.update({
            "model_path": model_path,
            "model_file": os.path.basename(model_path) if model_path else None,
            "model_alias": props.get("model_alias"),
            "n_ctx": settings.get("n_ctx", props.get("n_ctx")),
            "total_slots": props.get("total_slots"),
            "build_info": props.get("build_info"),
            "chat_template_head": (props.get("chat_template") or "")[:200] or None,
            "server_default_params": settings.get("params"),
        })
        if model_path:
            name = os.path.basename(model_path).upper()
            for tag in ("IQ4_XS", "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q6_K", "Q8_0", "F16", "BF16",
                        "IQ3_XXS", "IQ2_XXS", "Q3_K_M", "Q2_K"):
                if tag in name:
                    info["quantization"] = tag
                    break
    else:
        info["props"] = props
    if isinstance(models, dict):
        for entry in models.get("data", []) or []:
            meta = entry.get("meta") if isinstance(entry, dict) else None
            if meta:
                info["model_meta"] = meta
                break
    return info


def _config_dict(config: Any) -> Any:
    if dataclasses.is_dataclass(config):
        return dataclasses.asdict(config)
    return repr(config)


def _atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        json.dump(payload, tmp, ensure_ascii=False, indent=2, default=str)
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)


def write_run_manifest(
    log_dir: str | Path,
    config: Any,
    repos: Iterable[str | Path] = (),
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write ``<log_dir>/run_manifest.json`` with environment and configuration details."""
    import numpy

    log_dir = Path(log_dir)
    payload: dict[str, Any] = {
        "start_time": _now(),
        "end_time": None,
        "argv": list(sys.argv),
        "cwd": os.getcwd(),
        "config": _config_dict(config),
        "host": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "cpu_model": _cpu_model(),
            "cpu_count": os.cpu_count(),
            "ram_gb": _ram_gb(),
            "gpus": _gpus(),
        },
        "software": {
            "python": sys.version.split()[0],
            "python_executable": sys.executable,
            "numpy": numpy.__version__,
        },
        "repos": {Path(r).name: git_info(r) for r in repos},
    }
    for module in ("scipy", "sklearn"):
        try:
            payload["software"][module] = __import__(module).__version__
        except Exception:  # noqa: BLE001
            pass
    if getattr(config, "llm_backend", "legacy") == "openai":
        payload["llm_server"] = llm_server_info(config.llm_base_url)
    if extra:
        payload.update(extra)
    path = log_dir / MANIFEST_NAME
    _atomic_write(path, payload)
    return path


def sample_counts(log_dir: str | Path) -> dict[str, Any]:
    files = glob.glob(os.path.join(str(log_dir), "samples", "samples_*.json"))
    valid = 0
    best = None
    for name in files:
        try:
            with open(name, encoding="utf-8") as f:
                score = json.load(f).get("score")
        except (OSError, ValueError):
            continue
        if isinstance(score, (int, float)) and math.isfinite(score):
            valid += 1
            best = score if best is None else max(best, score)
    return {"total_samples": len(files), "valid_samples": valid, "best_score": best}


def finalize_run_manifest(log_dir: str | Path, status: str = "completed",
                          extra: dict[str, Any] | None = None) -> Path:
    """Add end time and sample statistics to an existing manifest."""
    path = Path(log_dir) / MANIFEST_NAME
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        payload = {}
    payload["end_time"] = _now()
    payload["status"] = status
    payload.update(sample_counts(log_dir))
    calls = Path(log_dir) / "llm_calls.jsonl"
    if calls.exists():
        payload["llm_calls_summary"] = summarize_llm_calls(calls)
    if extra:
        payload.update(extra)
    _atomic_write(path, payload)
    return path


def summarize_llm_calls(path: str | Path) -> dict[str, Any]:
    latencies, completion_tokens, prompt_tokens = [], [], []
    errors = truncated = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("error"):
                errors += 1
                continue
            if row.get("latency_s") is not None:
                latencies.append(row["latency_s"])
            usage = row.get("usage") or {}
            if usage.get("completion_tokens") is not None:
                completion_tokens.append(usage["completion_tokens"])
            if usage.get("prompt_tokens") is not None:
                prompt_tokens.append(usage["prompt_tokens"])
            if row.get("finish_reason") == "length":
                truncated += 1
    n = len(latencies)
    return {
        "successful_requests": n,
        "failed_attempts": errors,
        "truncated_responses": truncated,
        "mean_latency_s": sum(latencies) / n if n else None,
        "mean_completion_tokens": sum(completion_tokens) / len(completion_tokens) if completion_tokens else None,
        "mean_prompt_tokens": sum(prompt_tokens) / len(prompt_tokens) if prompt_tokens else None,
    }
