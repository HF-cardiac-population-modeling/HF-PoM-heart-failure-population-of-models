## Datasets

| File | Rows | One row represents | Key | Main contents |
|---|---:|---|---|---|
| `cell_subgroup_parameters.csv` | 394 | One model | `case_id` | Phenotype subgroup and corresponding healthy and HF parameter values |
| `healthy_PoM_phenotype_by_pcl.csv` | 394 | One healthy model | `case_id` | Biomarkers and phenotype flags at PCLs of 400, 600 and 1000 ms |
| `HF_PoM_phenotype_by_pcl.csv` | 394 | One HF model | `case_id` | Corresponding HF biomarkers and phenotype flags at the same PCLs |
| `restoration_condition_phenotype.csv` | 15,366 | One model under one restoration condition at one PCL | `case_id`, `pcl_ms`, `condition_name` | Restored parameter values, changes from the HF baseline and phenotype outcomes for 13 restoration conditions |

### `cell_subgroup_parameters.csv`

The table contains the 394 models used in the population analyses. Columns prefixed with `healthy_` and `HF_` give the corresponding parameter values before and after HF remodeling. The `subgroup` column contains the pacing-dependent phenotype classification.

The model parameters include SERCA uptake (`vup`), RyR activity (`kRyR`), CRU coupling (`kcoup`), T-tubule removal (`phi`), potassium-current conductances, NCX, sodium current, Na/K-pump activity and L-type Ca²⁺ current.

### Healthy and HF phenotype tables

`healthy_PoM_phenotype_by_pcl.csv` and `HF_PoM_phenotype_by_pcl.csv` have the same structure. Column suffixes indicate the pacing cycle length:

```text
_pcl400
_pcl600
_pcl1000
```

For each PCL, the tables report:

- `APD50` and `APD90`: action-potential durations;
- `Ca_amp`: Ca²⁺-transient amplitude;
- `Ca_dia`: diastolic cytosolic Ca²⁺;
- `CTD90`: Ca²⁺-transient duration to 90% recovery;
- `alternans_flag`: Ca²⁺ alternans;
- `pause_dad_flag` and `pacing_dad_flag`: pause and pacing DADs;
- `pause_ta_flag` and `pacing_ta_flag`: pause and pacing triggered activity.

Phenotype flags use `1` for present and `0` for absent. APD, CTD and PCL values are reported in milliseconds.

### `restoration_condition_phenotype.csv`

This long-format table contains results for 394 models, three PCLs and 13 single- or multi-target restoration conditions. Each row is uniquely identified by:

```text
case_id + pcl_ms + condition_name
```

The main column groups are:

- model metadata: `case_id`, `subgroup` and `pcl_ms`;
- restoration metadata: `condition_name`, `condition_type`, `n_restored_targets` and `restored_targets`;
- restored parameter values: columns prefixed with `cond_`;
- changes from the HF baseline: columns prefixed with `delta_from_hf_`;
- phenotype outcomes: alternans, pause/pacing DAD and pause/pacing TA flags;
- derived outcomes: `primary_phenotype_state` and `any_abnormal_flag`.

`primary_phenotype_state` is defined from Ca²⁺ alternans and pause DAD as `Neither`, `Alternans only`, `DAD only` or `Both`. `any_abnormal_flag` indicates the presence of Ca²⁺ alternans or pause DAD.
# Study-specific analysis and T-tubule code

This directory contains the study-specific code intended for public release: the Python workflows used for population generation and analysis, together with a standalone transverse-tubule (T-tubule) configuration module.

> **Public-release scope:** the Python scripts and `t_tubule_model/` are included. 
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
