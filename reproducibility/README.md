# SigVTA reproducibility materials

The task generator, model, reference implementations, and configuration templates build on TRACE-Net source revision `1f3167876be6173f86b0c9b28a8c7d71e383cbfb`. [Factor B calibration](factor_b_calibration.md) covers the AutoSOTA checkpoint refinement stage. `reported_metrics/` contains the aggregate outputs for the candidate-only and geometric DTW comparisons in Table 7 and Section 6.3.3, plus direct-threshold multivariate DTW results for both pool constructions.

## Candidate-only and geometric comparisons

Use an approved local copy of the SigVTA dataset, including the coded sample manifest and the SF-to-NW links. Run these commands from the repository root in a Python environment. The candidate-only CNN reported in the manuscript was run on CPU.

```sh
python -m pip install . "numpy>=2" scikit-learn numba
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python reproducibility/run_experiments.py --dataset /path/to/sigvta --output results --jobs 8
python reproducibility/candidate_neural.py --dataset /path/to/sigvta --output results --device cpu
python reproducibility/audit_results.py --results results
```

The first command that reads the dataset rebuilds the fixed split and candidate pools and fits the classical candidate-only and geometric baselines. The second fits the candidate-only CNN with three seeds. The last command checks the saved outputs and compares the ranking and rejection procedures. The generated `results/` directory contains sample-level records and is subject to the dataset access terms.

Exact reproduction of the archived main-model diagnostics requires the original TRACE-Net checkpoint and training and calibration records. Follow the manuscript's Data Availability statement for access to biometric trajectories and sample-level metadata.
