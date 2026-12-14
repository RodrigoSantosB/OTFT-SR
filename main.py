
import os
import random
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd

from llmsr import pipeline
from llmsr import config
from llmsr import config as config_lib
from llmsr import sampler
from llmsr import evaluator
from llmsr import provenance


parser = ArgumentParser()
parser.add_argument('--port', type=int, default=None)
parser.add_argument('--use_api', type=bool, default=False)
parser.add_argument('--api_model', type=str, default="gpt-3.5-turbo")
parser.add_argument('--spec_path', type=str)
parser.add_argument('--log_path', type=str, default="./logs/oscillator1")
parser.add_argument('--problem_name', type=str, default="oscillator1")
parser.add_argument('--run_id', type=int, default=1)
parser.add_argument('--use_rag', action='store_true',
                    help='Retrieve relevant arXiv literature and add it to generation prompts.')
parser.add_argument('--seed', type=int, default=None,
                    help='Optional Python/NumPy/PyTorch seed for paired experiments.')
parser.add_argument('--max_samples', type=int, default=10000,
                    help='Maximum number of LLM samples (default: 10000).')
parser.add_argument('--llm_backend', type=str, default='legacy', choices=['legacy', 'openai'],
                    help='"legacy": llm_engine server on :5000 (or OpenAI cloud via --use_api); '
                         '"openai": any OpenAI-compatible server such as llama.cpp llama-server.')
parser.add_argument('--llm_base_url', type=str, default='http://127.0.0.1:8080/v1')
parser.add_argument('--llm_model', type=str, default=None,
                    help='Model name/alias sent to the OpenAI-compatible server.')
parser.add_argument('--temperature', type=float, default=0.8)
parser.add_argument('--top_p', type=float, default=0.9)
parser.add_argument('--max_tokens', type=int, default=512)
parser.add_argument('--enable_thinking', action='store_true',
                    help='Let reasoning models (Qwen) think; disabled by default.')
args = parser.parse_args()




if __name__ == '__main__':
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        try:
            import torch
            torch.manual_seed(args.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(args.seed)
        except ImportError:
            pass
        sampler.Sampler._global_samples_nums = 1

    # Load config and parameters
    config = config.Config(use_api = args.use_api, 
                           api_model = args.api_model,
                           use_rag = args.use_rag,
                           problem_name = args.problem_name,
                           rag_log_dir = args.log_path,
                           llm_backend = args.llm_backend,
                           llm_base_url = args.llm_base_url,
                           llm_model = args.llm_model,
                           temperature = args.temperature,
                           top_p = args.top_p,
                           max_tokens = args.max_tokens,
                           seed = args.seed,
                           disable_thinking = not args.enable_thinking,)
    class_config = config_lib.ClassConfig(llm_class=sampler.select_llm_class(config),
                                          sandbox_class=evaluator.LocalSandbox)
    global_max_sample_num = args.max_samples

    # Load prompt specification
    with open(
        os.path.join(args.spec_path),
        encoding="utf-8",
    ) as f:
        specification = f.read()
    
    # Load dataset
    problem_name = args.problem_name
    df = pd.read_csv('./data/benchmarks/'+problem_name+'/train.csv')
    data = np.array(df)
    X = data[:, :-1]
    y = data[:, -1].reshape(-1)
    if 'torch' in args.spec_path:
        import torch
        X = torch.Tensor(X)
        y = torch.Tensor(y)
    data_dict = {'inputs': X, 'outputs': y}
    dataset = {'data': data_dict} 
    
    os.makedirs(args.log_path, exist_ok=True)
    provenance.write_run_manifest(args.log_path, config, repos=[Path(__file__).resolve().parent],
                                  extra={'spec_path': args.spec_path})
    status = 'failed'
    try:
        pipeline.main(
            specification=specification,
            inputs=dataset,
            config=config,
            max_sample_nums=global_max_sample_num,
            class_config=class_config,
            # log_dir = 'logs/m1jobs-mixtral-v10',
            log_dir=args.log_path,
        )
        status = 'completed'
    finally:
        provenance.finalize_run_manifest(args.log_path, status=status)
