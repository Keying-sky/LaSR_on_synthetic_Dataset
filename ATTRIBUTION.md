# Attribution

This project is derived from:

**LibraryAugmentedSymbolicRegression.jl**
- **Repository:** https://github.com/trishullab/LibraryAugmentedSymbolicRegression.jl
- **Original Author:** Miles Cranmer
- **License:** Apache License 2.0
- **Paper:** [https://arxiv.org/abs/2409.09359/](https://arxiv.org/abs/2409.09359/)

## Original Project Description

The original LaSR (Library Augmented Symbolic Regression) project introduces a novel approach to symbolic regression that leverages concept libraries to improve the discovery of mathematical expressions. The project demonstrates significant improvements over traditional methods on various benchmark datasets.

## Changes Made in This Version

### 30th August 2025 - Keying Song
- **Purpose:** Academic assignment for Data Intensive Science, University of Cambridge
- **Modifications:**
  - Regenerated 20 synthetic equations with `dataset_generation.jl`;
  - Manually generated hints for the synthetic dataset (in `data/synthetic_hints.json`);
  - Added the gplearn implementation in `experiments/gplearn.py`;
  - Separated the PySR implementation to `experiments/main_pysr.py`;
  - Modified the `LLMFunctions.jl` (for prompt construction method modifications) and `SymbolicRegression.jl` (corrected iteration recorder for both lasr and pysr) in `SymbolicRegression.jl/src/`;
  - `model.py` and `utils.py` for correctly extracting and writing the iteration log into the file "n_iterations.txt";
  - Modified the visulisation code for my own experiment results.

## License Compliance

This derivative work is distributed under the same Apache License 2.0 as the original project. All modifications are clearly documented and attributed appropriately.


## Acknowledgments

I acknowledge the original LaSR project authors for their excellent open-source code, enabling academic research and educational use. This project strictly follows the Apache 2.0 license requirements.
