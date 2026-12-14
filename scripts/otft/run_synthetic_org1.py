"""Executa LLM-SR nas curvas sintéticas p-OTFT da Org1."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llmsr import config, evaluator, pipeline, sampler  # noqa: E402
from prepare_synthetic_org1 import OUTPUT_ROOT, build_splits  # noqa: E402
from llm_run_options import add_llm_arguments, build_config, run_with_manifest, select_llm_class  # noqa: E402


class DeterministicSmokeLLM(sampler.LLM):
    """Hipótese polinomial determinística para verificar a integração do pipeline."""

    def draw_samples(self, prompt: str, config: object | None = None) -> list[str]:
        del prompt, config
        return [
            "    return parameters[0] + parameters[1] * gate_voltage_abs + "
            "parameters[2] * drain_voltage_abs + parameters[3] * gate_voltage_abs * drain_voltage_abs"
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--smoke", action="store_true", help="Usa amostrador determinístico, sem servidor LLM.")
    parser.add_argument(
        "--log-directory",
        type=Path,
        default=REPO_ROOT / "logs/otft/synthetic_org1",
    )
    add_llm_arguments(parser)
    arguments = parser.parse_args()
    if arguments.max_samples < 2:
        raise ValueError("--max-samples deve ser pelo menos 2.")

    split_paths = build_splits()
    train_frame = pd.read_csv(split_paths["train"])
    input_columns = ["VGS_abs_V", "VDS_abs_V"]
    inputs = train_frame[input_columns].to_numpy(dtype=np.float64)
    outputs = train_frame["log10_ID_abs_A"].to_numpy(dtype=np.float64)
    dataset = {"data": {"inputs": inputs, "outputs": outputs}}

    random.seed(arguments.seed)
    np.random.seed(arguments.seed)
    sampler.Sampler._global_samples_nums = 1
    experiment_config = build_config(config, arguments, "org1_otft_synthetic", arguments.log_directory)
    class_config = config.ClassConfig(
        llm_class=select_llm_class(
            sampler, experiment_config, DeterministicSmokeLLM if arguments.smoke else None),
        sandbox_class=evaluator.LocalSandbox,
    )
    specification_path = REPO_ROOT / "specs/otft/otft_synthetic_numpy.txt"
    specification = specification_path.read_text(encoding="utf-8")
    arguments.log_directory.mkdir(parents=True, exist_ok=True)

    print(f"Manifest de partição: {split_paths['manifest']}")
    print(f"Pontos de treino: {len(train_frame)}; entrada bivariada: {inputs.shape}")
    run_with_manifest(
        lambda: pipeline.main(
            specification=specification,
            inputs=dataset,
            config=experiment_config,
            max_sample_nums=arguments.max_samples,
            class_config=class_config,
            log_dir=str(arguments.log_directory),
        ),
        experiment_config,
        arguments.log_directory,
        extra={"smoke": arguments.smoke, "max_samples": arguments.max_samples,
               "specification": str(specification_path.relative_to(REPO_ROOT)),
               "split_manifest": str(Path(split_paths["manifest"]).resolve().relative_to(REPO_ROOT))},
    )


if __name__ == "__main__":
    main()
