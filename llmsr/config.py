# Copyright 2023 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Configuration of a LLMSR experiments
."""
from __future__ import annotations

import dataclasses
from typing import Type
import os

from llmsr import sampler
from llmsr import evaluator


@dataclasses.dataclass(frozen=True)
class ExperienceBufferConfig:
    """Configures Experience Buffer parameters.
    
    Args:
        functions_per_prompt (int): Number of previous hypotheses to include in prompts
        num_islands (int): Number of islands in experience buffer for diversity
        reset_period (int): Seconds between weakest island resets
        cluster_sampling_temperature_init (float): Initial cluster softmax sampling temperature
        cluster_sampling_temperature_period (int): Period for temperature decay
    """
    functions_per_prompt: int = 2 
    num_islands: int = 10 
    reset_period: int = 4 * 60 * 60
    cluster_sampling_temperature_init: float = 0.1
    cluster_sampling_temperature_period: int = 30_000


@dataclasses.dataclass(frozen=True)
class Config:
    """Configuration for LLMSR experiments.
   
   Args:
       experience_buffer: Evolution multi-population settings
       num_samplers (int): Number of parallel samplers
       num_evaluators (int): Number of parallel evaluators
       samples_per_prompt (int): Number of hypotheses per prompt
       evaluate_timeout_seconds (int): Hypothesis evaluation timeout
       use_api (bool): API usage flag
       use_rag (bool): Retrieve technical literature before sampling
       problem_name (str): Benchmark name used to select the literature query
       rag_log_dir (str | None): Directory where retrieved sources are recorded
       rag_cache_dir (str | None): Local literature cache directory
       llm_backend (str): "legacy" (llm_engine protocol on :5000 or OpenAI cloud API via
           use_api) or "openai" (any OpenAI-compatible server, e.g. llama.cpp llama-server)
       llm_base_url (str): Base URL of the OpenAI-compatible server (ending in /v1)
       llm_model (str | None): Model name/alias sent in requests (None -> server default)
       temperature, top_p, max_tokens: Sampling settings for the "openai" backend
       seed (int | None): Base sampling seed; each request uses seed + request counter
       disable_thinking (bool): Ask reasoning chat templates (Qwen) to skip thinking
   """
    experience_buffer: ExperienceBufferConfig = dataclasses.field(default_factory=ExperienceBufferConfig)
    num_samplers: int = 1 
    num_evaluators: int = 1
    samples_per_prompt: int = 4
    evaluate_timeout_seconds: int = 30  
    use_api: bool = False
    api_model: str = "gpt-3.5-turbo"
    use_rag: bool = False
    problem_name: str = "oscillator1"
    rag_log_dir: str | None = None
    rag_cache_dir: str | None = None
    llm_backend: str = "legacy"
    llm_base_url: str = "http://127.0.0.1:8080/v1"
    llm_model: str | None = None
    temperature: float = 0.8
    top_p: float = 0.9
    max_tokens: int = 512
    seed: int | None = None
    disable_thinking: bool = True


@dataclasses.dataclass()
class ClassConfig:
    llm_class: Type[sampler.LLM]
    sandbox_class: Type[evaluator.Sandbox]
