# SigVTA reproducibility materials

`dvsrc/`, `configs/`, `ablation/t2/configs/`, and `baselines/shared/repro_baselines_snapshot/` are from the saved TRACE-Net source revision `1f3167876be6173f86b0c9b28a8c7d71e383cbfb`. They contain the task generator, training and evaluation code, reference implementations, and configuration templates. `reported_metrics/` contains the aggregate outputs for the candidate-only and geometric DTW comparisons in Table 7 and Section 6.3.3, plus direct-threshold multivariate DTW results for both pool constructions.

## Candidate-only and geometric comparisons

Use an approved local copy of the SigVTA dataset, including the coded sample manifest and the SF-to-NW links. From this directory, install the benchmark and comparison dependencies into a Python environment, then run the following commands. The candidate-only CNN reported in the manuscript was run on CPU.

```sh
python -m pip install . scikit-learn numba
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python run_experiments.py --dataset /path/to/sigvta --output results --jobs 8
python candidate_neural.py --dataset /path/to/sigvta --output results --device cpu
python audit_results.py --results results
```

The first command that reads the dataset rebuilds the fixed split and candidate pools and fits the classical candidate-only and geometric baselines. The second fits the candidate-only CNN with three seeds. The last command checks the saved outputs and compares the ranking and rejection procedures. The generated `results/` directory contains sample-level records and is subject to the dataset access terms.

The published TRACE-Net checkpoint, original per-task predictions, and complete November training and calibration records are separate inputs for exact reproduction of the archived main-model diagnostics. Follow the manuscript's Data Availability statement for access to biometric trajectories and sample-level metadata.
