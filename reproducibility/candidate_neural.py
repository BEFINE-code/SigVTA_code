"""Supplement the feature baseline with a candidate-only neural classifier."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from torch import nn

from dvsrc.data import RenderConfig, SignatureStore, TrajectoryRenderer, build_point_features
from dvsrc.utils import atomic_json, read_jsonl, write_jsonl
from run_experiments import BOOTSTRAPS, SPLIT_DIGEST, eligibility_auc_ci, summarize_candidate_rank


class CandidateEncoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.sequence = nn.Sequential(
            nn.Conv1d(channels, 16, 7, stride=2, padding=3), nn.ReLU(),
            nn.Conv1d(16, 24, 5, stride=2, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(),
        )
        self.image = nn.Sequential(
            nn.Conv2d(1, 12, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(12, 20, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(20, 24, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 4)), nn.Flatten(),
        )
        self.classifier = nn.Sequential(nn.Linear(288, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, sequence, image):
        return self.classifier(torch.cat((self.sequence(sequence), self.image(image)), dim=1)).squeeze(1)


def extract_inputs(store, samples):
    renderer = TrajectoryRenderer(RenderConfig(width=112, height=56, margin=5, line_width=1))
    sequences, images = [], []
    for sample in samples:
        raw = store.load_csv(sample["sample_id"])
        time = max(float(raw[-1, 0] - raw[0, 0]), 0.0)
        points = build_point_features(raw)
        points = points[np.linspace(0, len(points) - 1, 128).astype(int)]
        scalar = np.tile([np.log1p(time), np.log1p(len(raw))], (len(points), 1))
        sequences.append(np.column_stack((points, scalar)))
        image, _ = renderer.render(raw)
        images.append((255 - np.asarray(image)).astype(np.float32)[None, :, :] / 255)
    return np.asarray(sequences, dtype=np.float32), np.asarray(images, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    protocol = args.output / "protocol"
    record = json.loads((protocol / "split.json").read_text(encoding="utf-8"))
    if record["split_digest"] != SPLIT_DIGEST:
        raise ValueError("Unexpected split")
    store = SignatureStore(args.dataset)
    split_rows = {name: read_jsonl(protocol / f"{name}.jsonl") for name in record["splits"]}
    designated = {row["candidate_ids"][row["target_index"]] for rows in split_rows.values()
                  for row in rows if row["target_index"] >= 0}
    normal = sorted((row for row in store.samples.values() if row["state"] == "NW"),
                    key=lambda row: row["sample_id"])
    owner_split = {writer: name for name, writers in record["splits"].items() for writer in writers}
    indices = defaultdict(list)
    for i, row in enumerate(normal):
        indices[owner_split[row["writer_id"]]].append(i)
    targets = np.array([row["sample_id"] in designated for row in normal], dtype=np.float32)
    sequences, images = extract_inputs(store, normal)
    train = sequences[indices["train"]]
    sequences = (sequences - train.mean((0, 1))) / train.std((0, 1)).clip(min=1e-6)
    device = torch.device(args.device)
    x = torch.as_tensor(sequences.transpose(0, 2, 1), device=device)
    image = torch.as_tensor(images, device=device)
    y = torch.as_tensor(targets, device=device)
    out = args.output / "candidate_only_neural"
    out.mkdir(exist_ok=True)
    best_by_seed = {}
    chosen_test_scores = []
    for seed in (42, 1, 2024):
        torch.manual_seed(seed)
        order_rng = np.random.default_rng(seed)
        model = CandidateEncoder(x.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        criterion = nn.BCEWithLogitsLoss()
        best_auc, best_epoch, best_weights = -1, -1, None
        for epoch in range(1, 21):
            model.train()
            for batch in np.array_split(order_rng.permutation(indices["train"]), 18):
                optimizer.zero_grad()
                loss = criterion(model(x[batch], image[batch]), y[batch])
                loss.backward()
                optimizer.step()
            model.eval()
            val = indices["val"]
            with torch.inference_mode():
                val_scores = model(x[val], image[val]).sigmoid().cpu().numpy()
            auc = float(roc_auc_score(targets[val], val_scores))
            if auc > best_auc:
                best_auc, best_epoch = auc, epoch
                best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        model.load_state_dict(best_weights)
        torch.save(best_weights, out / f"seed_{seed}.pt")
        with torch.inference_mode():
            chosen_test_scores.append(model(x[indices["test"]], image[indices["test"]]).sigmoid().cpu().numpy())
        best_by_seed[seed] = {"val_auc": best_auc, "epoch": best_epoch}
        print(f"Neural seed {seed}: best val epoch {best_epoch}, AUROC={best_auc:.4f}", flush=True)
    test_rows = [normal[i] for i in indices["test"]]
    labels = targets[indices["test"]]
    scores = np.mean(chosen_test_scores, axis=0).astype(np.float64)
    test_by_id = {row["sample_id"]: float(score) for row, score in zip(test_rows, scores, strict=True)}
    result = {
        "inputs": "Candidate-only trajectory features and grayscale rendering; no query, IDs or metadata",
        "selection": "Highest validation eligibility AUROC per seed over 20 epochs, first epoch on ties; test uses mean of 3 seed probabilities",
        "best_by_seed": best_by_seed, "device": args.device, "bootstrap_replicates": BOOTSTRAPS,
        "test": {"n_signatures": len(labels), "n_eligible": int(labels.sum()),
                 "auc": float(roc_auc_score(labels, scores)),
                 "auc_writer_ci95": eligibility_auc_ci(test_rows, labels, scores),
                 "average_precision": float(average_precision_score(labels, scores)),
                 "balanced_accuracy_at_0_5": float(balanced_accuracy_score(labels, scores >= 0.5))},
        "rank_1_original": summarize_candidate_rank(split_rows["test"], test_by_id),
        "rank_1_matched": summarize_candidate_rank(read_jsonl(protocol / "test_matched.jsonl"), test_by_id),
    }
    atomic_json(out / "metrics.json", result)
    write_jsonl(out / "test_nw_scores.jsonl", (
        {"sample_id": row["sample_id"], "writer_id": row["writer_id"], "eligible": int(label),
         "score": float(score), "seed_scores": [float(p[i]) for p in chosen_test_scores]}
        for i, (row, label, score) in enumerate(zip(test_rows, labels, scores, strict=True))
    ))
    print("Neural candidate-only complete", flush=True)


if __name__ == "__main__":
    main()
