"""Check saved predictions and replay the original multivariate B6 decision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from dvsrc.utils import atomic_json, read_jsonl, stable_hash
from run_experiments import SPLIT_DIGEST, ranking_credit, writer_mean_ci


def load_scores(path, episodes):
    records = read_jsonl(path)
    if [record["episode_id"] for record in records] != [row["episode_id"] for row in episodes]:
        raise ValueError(f"Score rows are out of order: {path}")
    scores = np.asarray([record["candidate_scores"] for record in records])
    if scores.shape != (len(episodes), 5) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid DTW scores: {path}")
    return scores


def verify_protocol(path):
    record = json.loads((path / "split.json").read_text(encoding="utf-8"))
    if stable_hash(record["splits"]) != SPLIT_DIGEST:
        raise ValueError("Writer split hash mismatch")
    for split in ("val", "test"):
        original = read_jsonl(path / f"{split}.jsonl")
        matched = read_jsonl(path / f"{split}_matched.jsonl")
        assert stable_hash(original) == record["episode_digests"][split]
        assert len(original) == len(matched) == 2304
        assert {row["target_writer_id"] for row in matched} == set(record["splits"][split])
        assert len({(row["query_id"], row["episode_type"], row["candidate_pool_hash"])
                    for row in matched}) == 2304
        targets = {row["query_id"]: row["candidate_ids"][row["target_index"]]
                   for row in original if row["target_index"] >= 0}
        eligible = {row["candidate_ids"][row["target_index"]]: row["target_writer_id"]
                    for row in original if row["target_index"] >= 0}
        for a, b in zip(original, matched, strict=True):
            assert all(a[k] == b[k] for k in ("episode_id", "episode_type", "target_writer_id",
                                              "query_id", "target_index", "query_group_id"))
            assert len(set(b["candidate_ids"])) == 5
            assert all(eligible.get(s) == b["target_writer_id"] for s in b["candidate_ids"])
            if b["target_index"] >= 0:
                assert b["candidate_ids"][b["target_index"]] == targets[b["query_id"]]
            if b["episode_type"] == "source_absent":
                assert targets[b["query_id"]] not in b["candidate_ids"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    root = args.results
    verify_protocol(root / "protocol")
    original = {name: read_jsonl(root / "protocol" / f"{name}.jsonl") for name in ("val", "test")}
    matched = read_jsonl(root / "protocol" / "test_matched.jsonl")
    targets = {name: np.array([r["target_index"] for r in rows]) for name, rows in original.items()}

    # Same quantiles, scale and final joint-probability argmax as dvsrc.cli dtw.
    b6 = root / "dtw" / "original" / "multivariate_xy_pressure_speed"
    val = load_scores(b6 / "val_scores.jsonl", original["val"])
    best = val.max(axis=1)
    thresholds = np.quantile(best, np.linspace(0.02, 0.98, 97))
    validation = (np.where(best[:, None] >= thresholds, val.argmax(axis=1)[:, None], -1)
                  == targets["val"][:, None]).mean(axis=0)
    threshold = float(thresholds[validation.argmax()])
    scale = max(float(np.std(best)), 1e-5)
    scores = load_scores(b6 / "test_scores.jsonl", original["test"])
    exist = expit((scores.max(axis=1) - threshold) / scale)
    ranking = softmax((scores - scores.max(axis=1, keepdims=True)) / scale, axis=1)
    prediction = np.column_stack((exist[:, None] * ranking, 1 - exist)).argmax(axis=1)
    prediction[prediction == 5] = -1
    result = {
        "historical_multivariate_b6_replay": {
            "threshold": threshold, "scale": scale, "test_e0": float((prediction == targets["test"]).mean()),
            "test_rank_1": float((scores.argmax(axis=1)[targets["test"] >= 0]
                                  == targets["test"][targets["test"] >= 0]).mean()),
        },
        "geometry_paired_matched_minus_original": {},
    }

    metrics = json.loads((root / "dtw" / "metrics.json").read_text(encoding="utf-8"))
    target = targets["test"]
    present = target >= 0
    hits, ranks, fixed_hits = {}, {}, {}
    original_threshold = metrics["protocols"]["original"]["geometry_xy"]["test"]["operating_points"]["joint_accuracy"]["threshold"]
    for variant, pool in (("original", original["test"]), ("matched", matched)):
        xy_scores = load_scores(root / "dtw" / variant / "geometry_xy" / "test_scores.jsonl", pool)
        operating_point = metrics["protocols"][variant]["geometry_xy"]["test"]["operating_points"]["joint_accuracy"]
        ranked = xy_scores.argmax(axis=1)
        decisions = np.where(xy_scores.max(axis=1) >= operating_point["threshold"], ranked, -1)
        hits[variant] = decisions == target
        fixed_hits[variant] = np.where(xy_scores.max(axis=1) >= original_threshold, ranked, -1) == target
        ranks[variant] = ranked[present] == target[present]
        assert hits[variant].sum() == operating_point["n_correct"]
    present_rows = [row for row in original["test"] if row["target_index"] >= 0]
    for metric, rows, correct in (("e0", original["test"], hits),
                                  ("e0_at_original_threshold", original["test"], fixed_hits),
                                  ("rank_1", present_rows, ranks)):
        delta = correct["matched"].astype(float) - correct["original"]
        result["geometry_paired_matched_minus_original"][metric] = {
            "delta": float(delta.mean()), "writer_ci95": writer_mean_ci(rows, delta),
            "matched": float(correct["matched"].mean()), "original": float(correct["original"].mean()),
        }
    scored_nw = read_jsonl(root / "candidate_only_neural" / "test_nw_scores.jsonl")
    scores_by_id = {row["sample_id"]: row["score"] for row in scored_nw}
    neural = {}
    for variant, pool in (("original", original["test"]), ("matched", matched)):
        scored_pools = np.array([[scores_by_id[s] for s in row["candidate_ids"]]
                                 for row in pool if row["target_index"] >= 0])
        higher, tied = ranking_credit(scored_pools, target[present])
        neural[variant] = (higher == 0) / tied
    neural_delta = neural["matched"] - neural["original"]
    result["neural_candidate_only_paired_rank1_matched_minus_original"] = {
        "delta": float(neural_delta.mean()), "writer_ci95": writer_mean_ci(present_rows, neural_delta),
    }
    atomic_json(root / "audit.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
