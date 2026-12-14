"""Runs LLM-SR on the Org2 synthetic p-OTFT curves."""
from __future__ import annotations
import argparse,random,sys
from pathlib import Path
import numpy as np,pandas as pd
REPO_ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO_ROOT)); sys.path.insert(0,str(Path(__file__).resolve().parent))
from llmsr import config,evaluator,pipeline,sampler
from prepare_synthetic_org2 import OUTPUT_ROOT,build_splits
from llm_run_options import add_llm_arguments,build_config,run_with_manifest,select_llm_class
class DeterministicSmokeLLM(sampler.LLM):
    def draw_samples(self,prompt:str,config:object|None=None)->list[str]:
        del prompt,config
        return ["    return parameters[0] + parameters[1] * gate_voltage_abs + parameters[2] * drain_voltage_abs + parameters[3] * gate_voltage_abs * drain_voltage_abs"]
def main()->None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--max-samples",type=int,default=100); parser.add_argument("--seed",type=int,default=7); parser.add_argument("--smoke",action="store_true"); parser.add_argument("--log-directory",type=Path,default=REPO_ROOT/"logs/otft/org2_synthetic"); add_llm_arguments(parser); args=parser.parse_args()
    if args.max_samples<2: raise ValueError("--max-samples must be >= 2")
    paths=build_splits(); frame=pd.read_csv(paths["train"]); columns=["VGS_abs_V","VDS_abs_V"]
    dataset={"data":{"inputs":frame[columns].to_numpy(dtype=np.float64),"outputs":frame["log10_ID_abs_A"].to_numpy(dtype=np.float64)}}
    random.seed(args.seed); np.random.seed(args.seed); sampler.Sampler._global_samples_nums=1
    experiment=build_config(config,args,"org2_otft_synthetic",args.log_directory)
    classes=config.ClassConfig(llm_class=select_llm_class(sampler,experiment,DeterministicSmokeLLM if args.smoke else None),sandbox_class=evaluator.LocalSandbox)
    spec_path=REPO_ROOT/"specs/otft/otft_synthetic_org2_numpy.txt"; specification=spec_path.read_text(encoding="utf-8")
    args.log_directory.mkdir(parents=True,exist_ok=True); print(f"Split manifest: {paths['manifest']}; training shape: {dataset['data']['inputs'].shape}")
    run_with_manifest(lambda: pipeline.main(specification=specification,inputs=dataset,config=experiment,max_sample_nums=args.max_samples,class_config=classes,log_dir=str(args.log_directory)),experiment,args.log_directory,extra={"smoke":args.smoke,"max_samples":args.max_samples,"specification":str(spec_path.relative_to(REPO_ROOT)),"split_manifest":str(Path(paths["manifest"]).resolve().relative_to(REPO_ROOT))})
if __name__=="__main__": main()
