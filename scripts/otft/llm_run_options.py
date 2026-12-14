"""Shared LLM / RAG / provenance options for the synthetic p-OTFT LLM-SR runners."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]


def add_llm_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--use-rag", action="store_true",
                        help="Add retrieved arXiv OTFT literature to the prompts.")
    parser.add_argument("--llm-backend", choices=["legacy", "openai"], default="legacy",
                        help="legacy: llm_engine/engine.py on :5000; openai: OpenAI-compatible server (llama-server).")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default=None, help="Model alias sent to the server.")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--enable-thinking", action="store_true",
                        help="Allow reasoning models to think (disabled by default).")


def build_config(config_module: Any, args: argparse.Namespace, problem_name: str, log_dir: Path):
    return config_module.Config(
        problem_name=problem_name,
        use_rag=args.use_rag,
        rag_log_dir=str(log_dir),
        llm_backend=args.llm_backend,
        llm_base_url=args.base_url,
        llm_model=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
        disable_thinking=not args.enable_thinking,
    )


def select_llm_class(sampler_module: Any, experiment_config: Any, smoke_class: type | None):
    if smoke_class is not None:
        return smoke_class
    return sampler_module.select_llm_class(experiment_config)


def run_with_manifest(run: Callable[[], None], experiment_config: Any, log_dir: Path,
                      extra: dict[str, Any] | None = None) -> None:
    """Write run_manifest.json, execute ``run`` and finalize the manifest (also on failure)."""
    from llmsr import provenance

    log_dir.mkdir(parents=True, exist_ok=True)
    provenance.write_run_manifest(
        log_dir, experiment_config,
        repos=[REPO_ROOT],
        extra=extra,
    )
    status = "failed"
    try:
        run()
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        provenance.finalize_run_manifest(log_dir, status=status)
