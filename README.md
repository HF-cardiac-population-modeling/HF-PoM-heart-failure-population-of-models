# Study-specific analysis and T-tubule code

This directory contains the study-specific code intended for public release: the Python workflows used for population generation and analysis, together with a standalone transverse-tubule (T-tubule) configuration module.

> **Public-release scope:** the Python scripts and `t_tubule_model/` are included. The complete CUDA/C++ implementation in `cell_model/` is not part of this release.

The underlying previously published rabbit ventricular-myocyte model is available at:

https://bitbucket.org/quslab/long-lasting-spark-model/src

## Python scripts

- `sobol_parameter_sampling.py` generates scrambled Sobol samples for 12 model parameters and scales them to the ranges used in the population-of-models analysis.
- `cardiac_biomarker_analysis.py` calculates APD50, APD90, Ca-transient amplitude, CTD90, and diastolic Ca2+, and detects Ca2+ alternans, delayed afterdepolarizations (DADs), and triggered activity (TA).
- `subgroup_classification.py` assigns phenotype states at individual pacing cycle lengths and classifies models into pacing-dependent phenotype subgroups.
- `phenotype_transition_fractions.py` calculates phenotype improvement and induction fractions by comparing baseline and restoration outcomes.
- `parameter_analysis.py` performs Kruskal-Wallis tests, epsilon-squared effect-size analysis, cross-validated multinomial logistic regression, permutation importance, and combined parameter ranking.

## T-tubule module

`t_tubule_model/` contains the CRU-level T-tubule configuration logic used in the study. Surface CRUs retain membrane access, whereas internal CRUs can be independently detubulated according to a specified removal probability. Detubulated CRUs have their local L-type Ca2+ channel count and Na+/Ca2+ exchanger scale set to zero.

- `t_tubule_model/TTubuleModel.hpp`: header-only T-tubule configuration generator.
- `t_tubule_model/example.cpp`: minimal standalone example.
- `t_tubule_model/README.md`: detailed model representation, reproducibility notes, and usage instructions.

## Requirements

Python 3.10 or later is recommended for the analysis scripts:

```bash
python -m pip install numpy pandas scipy scikit-learn
```

`subgroup_classification.py` and `phenotype_transition_fractions.py` use only the Python standard library. The other Python scripts require one or more of the packages listed above.

The standalone T-tubule example requires a C++11-compatible compiler:

```bash
cd t_tubule_model
g++ -std=c++11 example.cpp -o ttubule_example
./ttubule_example 0.30 1337
```

The first argument is the probability of removing an internal T-tubule-associated CRU, and the optional second argument is the random seed.
