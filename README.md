# TRACE-Net code release

This folder contains the code, experiment configurations, and tests needed to inspect and rerun TRACE-Net. It intentionally excludes datasets, caches, checkpoints, predictions, logs, and sample-level results.

## SigVTA reproducibility

See the [reproduction instructions and aggregate metrics](reproducibility/) for the candidate-only and DTW comparisons. With an approved local copy of SigVTA, run [run_experiments.py](reproducibility/run_experiments.py), then [candidate_neural.py](reproducibility/candidate_neural.py), and finally [audit_results.py](reproducibility/audit_results.py).

## Included

- `dvsrc/`: model, data processing, training, evaluation, and command-line interface.
- `configs/`: SigVTA T1 experiment configurations.
- `ablation/`: T1, T1 SF-hack, and T2 ablation runners and configurations.
- `baselines/shared/repro_baselines_snapshot/`: external baseline implementations.
- `tests/`: code-level regression tests.

Datasets and trained weights must be prepared separately. Several launchers expect the local dataset and protocol directories used by the original experiments.
