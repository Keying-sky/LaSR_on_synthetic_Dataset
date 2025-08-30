# LaSR: Library augmented Symbolic Regression (Modified for Academic Assignment)

## Declaration

- **This project is based on the original LaSR project and modified for academic assignment purposes.**
- **No auto-generation tools were used in this project except for the bibtex generations.**

**Original Project:**
- **Repository:** [https://github.com/trishullab/LibraryAugmentedSymbolicRegression.jl](https://github.com/trishullab/LibraryAugmentedSymbolicRegression.jl)
- **Original Author:** Miles Cranmer
- **License:** Apache License 2.0
- **Paper:** [https://arxiv.org/abs/2409.09359/](https://arxiv.org/abs/2409.09359/)

**Modifications:**
- **Modified by:** Keying Song (ks2146)
- **Purpose:** Academic assignment for Data Intensive Science, University of Cambridge
- **Key Changes:**
  - Regenerated 20 synthetic equations with `dataset_generation.jl`;
  - Manually generated hints for the synthetic dataset (in `data/synthetic_hints.json`);
  - Added the gplearn implementation in `experiments/gplearn.py`;
  - Separated the PySR implementation to `experiments/main_pysr.py`;
  - Modified the `LLMFunctions.jl` (for prompt construction method modifications) and `SymbolicRegression.jl` (corrected iteration recorder for both lasr and pysr) in `SymbolicRegression.jl/src/`;
  - `model.py` and `utils.py` for correctly extracting and writing the iteration log into the file "n_iterations.txt";
  - Modified the visulisation code for my own experiment results.
- **Experimental Results:**
  - The raw results of experiment 1 (LaSR on Synthetic Dataset) were stored in `final_res/` and collated in 
  `all_equations.json`. Exp_0, 1, 2, 3, 4 represented p=0.1%, p=0.5%, p=1%, PySR and p=1% (with hints) respectively.
  - The raw results of experiment 2 (Asymmetric Comparison Between LaSR and Traditional SR Methods) were stored in `gplearn_res/` and `pysr_res/` repectively.
  - The raw results of experiment 3 (Ablation Study on SRSD Dataset) were stored in `ablation_res/` and collated in `all_ablations.json`. Exp_0, 1, 2, 3, 4, 5, 6 represented "Llama3 - 0.01% - Hints", "Llama3 - 0.01%", "Llama3 - 0.01% - No Vars", "Llama3 - 0.01% - No Concept", "Llama3 - 0.01% - No Concept Evol", "Llama3 - 0.01% - No Concept Crossover", "PySR", respectively.

---
# Instrudction:
<center style="font-weight: bold;">
    <a href="https://trishullab.github.io/lasr-web/">Website</a> | 
    <a href="https://arxiv.org/abs/2409.09359/">Paper</a> | 
    <a href="https://trishullab.github.io/lasr-web/static/lasr-slides.pdf">Slides</a>
</center>

**Purpose**: This branch contains code to run LaSR on the synthetic dataset, the Feynman Equations dataset, and the bigbench dataset. We hope this is useful for future work which wishes to compare against LaSR.

## Installation and Usage


```bash
# Original installation steps remain the same

# Install Julia
$ curl -fsSL https://install.julialang.org | sh

# Make a new python environment (I'm using Anaconda; feel free to use your favorite package manager).
$ conda create --name lasr python==3.10
$ conda activate lasr
$ vim pysr/juliapkg.jl
# {
#     "julia": "~1.6.7, ~1.7, ~1.8, ~1.9, =1.10.0, ^1.10.3",
#     "packages": {
#         "SymbolicRegression": {
#             "uuid": "8254be44-1295-4e6a-a16d-46603ac705cb",
#             "dev": true,
#             "path": "<PREPEND WITH ABSOLUTE PATH TO PROJECT DIRECTORY>/SymbolicRegression.jl"
#         },
#         "Serialization": {
#             "uuid": "9e88b42a-f829-5b0c-bbe9-9e923198166b",
#             "version": "1"
#         }
#     }
# }
(lasr) $ pip install .
(lasr) $ cat vllm_api.key
token-abc123
# ^ There is no newline at the end of the file.
(lasr) $ python -m experiments.main --use_llm --use_prompt_evol --model "meta-llama/Meta-Llama-3-8B-Instruct" --api_key "vllm_api.key" --model_url "http://localhost:11440/v1" --exp_idx 0 --dataset_path data/FeynmanEquations.csv  --dataset "Feynman" --start_idx 0 
# For more commands, read `run.sh`

# To run bigbench experiments
(lasr) $ unzip bigbench/csvs.zip # Use the pre-generated datasets.
(lasr) $ open bigbench/generate_datasets.ipynb # Follow instructions to generate bigbench datasets. Might require $ pip install bigbench
(lasr) $ julia search.jl # Edit the file to change the dataset path and other parameters
(lasr) $ open bigbench/evaluate_equations.ipynb # Follow instructions to evaluate the equations found by LaSR


# VLLM Setup: https://docs.vllm.ai/en/latest/
$ conda activate vllm
(vllm) $ CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m vllm.entrypoints.openai.api_server --model meta-llama/Meta-Llama-3-8B-Instruct --api-key token-abc123 --port 11440 --tensor-parallel-size 8 --disable-log-requests --block-size 32 --swap-space 4

#  The Julia code doesn't validate the backend API. I used this to validate the backend API:
curl {your_model_url}/chat/completions \
-H "Content-Type: application/json" \
-H "Authorization: Bearer {your_api_key}" \
-d '{
"model": "{your_model_name}",
"messages": [
  {
    "role": "system",
    "content": "You are a helpful assistant."
  },
  {
    "role": "user",
    "content": "Hello!"
  }
]
}' 
```

## Acknowledgments

I acknowledge the original LaSR project authors for their excellent open-source code, enabling academic research and educational use. This project strictly follows the Apache 2.0 license requirements.
