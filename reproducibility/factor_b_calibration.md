# AutoSOTA Factor B calibration

Factor B predicts whether an SF query's source template is present in the candidate pool. This stage loads a trained conditional A/B/C checkpoint and fits the source-presence modules on balanced training episodes. It uses validation episodes for checkpoint selection. The code here is the standalone Factor B stage recovered from the AutoSOTA backup. The historical seed-42 result also used a specific initialization and later calibration and decoding stages.

From the repository root, install the package with `python -m pip install . "numpy>=2"`. Prepare the T2 benchmark for the same writer split and model configuration as the input checkpoint. Use a checkpoint produced by a trusted training run. Start from its matching YAML and update the dataset and benchmark paths for your machine. The benchmark should include the main T2 and balanced Factor B episodes. When `t2_balanced_a_enabled` is set, provide the balanced Factor A and present-only Factor C evaluation views as well.

```sh
python -m dvsrc.cli calibrate-factor-b --config /path/to/local-t2.yaml --checkpoint /path/to/t2-checkpoint.pt --seed 42 --epochs 4 --output runs/factor-b
```

The output directory must be empty or new. `train.t2_b_pos_weight` controls the weight on source-present examples and defaults to 1. The default selection metric is validation balanced Factor B accuracy. Set `train.t2_b_select_on_e0: true` to select by validation E0 with a small source-present recall bonus. With that option, epochs satisfying the configured recall and Rank-1 gates take priority. If every epoch misses a gate, the run keeps the best ungated E0 and records gate status in the history.

The output includes `best_b_cal.pt`, `last_b_cal.pt`, validation history, and E0/E1/E2 metrics for validation and test. Prediction exports contain sample-level data and follow the SigVTA dataset access terms.
