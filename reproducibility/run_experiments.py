"""CPU controls for the R3 five-candidate OS-STA protocol."""

from __future__ import annotations

import argparse
import math
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np
from numba import njit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dvsrc.baselines import _trajectory, dtw_distance, global_features
from dvsrc.data import SignatureStore, T1SingleSplitBuilder, T2SingleSplitBuilder
from dvsrc.utils import atomic_json, stable_hash, write_jsonl


SEED = 20260731
SPLIT_DIGEST = "ba64c09c53119be31f357c089987f706eb3266e4348d8398ff5d88e83dc0c48d"
COUNTS_PER_WRITER = {"source_present": 96, "source_absent": 48, "rf_no_source": 48}
BOOTSTRAPS = 10_000


def build_protocol(store, out):
    writer_ids = sorted({row["writer_id"] for row in store.samples.values()})
    random.Random(SEED).shuffle(writer_ids)
    split = {}
    offset = 0
    for name, size in T1SingleSplitBuilder.SPLIT_SIZES.items():
        split[name] = writer_ids[offset:offset + size]
        offset += size
    if stable_hash(split) != SPLIT_DIGEST:
        raise ValueError("Writer split does not match the archived R3 hash")

    builder = T2SingleSplitBuilder(store, out, seed=SEED, candidate_count=5)
    pools = {name: builder._build_split(name, ids) for name, ids in split.items()}
    for name, rows in pools.items():
        expected = {key: len(split[name]) * count for key, count in COUNTS_PER_WRITER.items()}
        if Counter(row["episode_type"] for row in rows) != expected:
            raise ValueError(f"Unexpected episode composition: {name}")
        if len({row["query_group_id"] for row in rows if row["target_index"] >= 0}) != 8 * len(split[name]):
            raise ValueError(f"Unexpected number of source-present queries: {name}")
        write_jsonl(out / "protocol" / f"{name}.jsonl", rows)
    atomic_json(out / "protocol" / "split.json", {
        "splits": split, "split_digest": SPLIT_DIGEST,
        "episode_digests": {name: stable_hash(rows) for name, rows in pools.items()},
    })
    return split, pools


def matched_pools(rows, eligible_by_writer, split):
    """Preserve cases and source positions; draw unique pools of eligible NWs per query/type."""
    rng = random.Random(SEED + {"val": 2751, "test": 3851}[split])
    sampled = defaultdict(set)
    matched = []
    for row in rows:
        source_index = row["target_index"]
        eligible = eligible_by_writer[row["target_writer_id"]]
        source = row["candidate_ids"][source_index] if source_index >= 0 else None
        excluded = row["reference_nw_index"] if row["episode_type"] != "rf_no_source" else None
        if excluded is not None:
            excluded = int(excluded)
        options = [sample for index, sample in sorted(eligible.items()) if index != excluded]
        key = (row["query_id"], row["episode_type"])
        unused = [pool for pool in combinations(options, 4 if source is not None else 5)
                  if pool not in sampled[key]]
        selection = rng.choice(unused)
        sampled[key].add(selection)
        candidates = list(selection)
        rng.shuffle(candidates)
        if source is not None:
            if source != eligible[excluded]:
                raise ValueError("Original source disagrees with the annotated NW index")
            candidates.insert(source_index, source)
        matched.append({**row, "candidate_ids": candidates,
                        "candidate_pool_hash": stable_hash(sorted(candidates)),
                        "control_pool": "all_candidates_eligible"})
    return matched


def writer_mean_ci(rows, values):
    groups = defaultdict(list)
    for row, value in zip(rows, values, strict=True):
        groups[row["target_writer_id"]].append(value)
    means = np.array([np.mean(groups[writer]) for writer in sorted(groups)])
    rng = np.random.default_rng(42)
    draws = rng.integers(len(means), size=(BOOTSTRAPS, len(means)))
    return np.quantile(means[draws].mean(axis=1), [.025, .975]).tolist()


def eligibility_auc_ci(rows, labels, scores):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["writer_id"]].append(i)
    indices = np.array([groups[writer] for writer in sorted(groups)])
    rng = np.random.default_rng(42)
    # With exactly 8 eligible and 12 ineligible NWs per writer, the bootstrap AUC
    # is the mean of the pairwise AUCs between the sampled positive/negative writers.
    positives = scores[indices][labels[indices] == 1].reshape(len(indices), 8)
    negatives = scores[indices][labels[indices] == 0].reshape(len(indices), 12)
    comparisons = positives[:, None, :, None] - negatives[None, :, None, :]
    auc_matrix = ((comparisons > 0) + 0.5 * (comparisons == 0)).mean(axis=(2, 3))
    draws = rng.integers(len(indices), size=(BOOTSTRAPS, len(indices)))
    samples = auc_matrix[draws[:, :, None], draws[:, None, :]].mean(axis=(1, 2))
    return np.quantile(samples, [.025, .975]).tolist()


def ranking_credit(scores, targets):
    source = scores[np.arange(len(targets)), targets]
    higher = (scores > source[:, None]).sum(axis=1)
    tied = (scores == source[:, None]).sum(axis=1)
    return higher, tied


def summarize_candidate_rank(rows, score_by_id):
    present_rows = [row for row in rows if row["target_index"] >= 0]
    targets = np.array([row["target_index"] for row in present_rows])
    scores = np.array([[score_by_id[s] for s in row["candidate_ids"]] for row in present_rows])
    higher, tied = ranking_credit(scores, targets)
    credit = (higher == 0) / tied
    interval = writer_mean_ci(present_rows, credit)
    return {"n": len(targets), "rank_1": float(credit.mean()), "rank_1_writer_ci95": interval,
            "rank_1_delta_random": float(credit.mean() - 0.2),
            "rank_1_delta_random_writer_ci95": [bound - 0.2 for bound in interval]}


def candidate_only(store, split, pools, matched, designated, out):
    owner_split = {writer: name for name, writers in split.items() for writer in writers}
    normal = sorted((row for row in store.samples.values() if row["state"] == "NW"),
                    key=lambda row: row["sample_id"])
    features = np.stack([global_features(store.load_csv(row["sample_id"])) for row in normal])
    if not np.isfinite(features).all():
        raise ValueError("Non-finite NW feature")
    labels = np.array([row["sample_id"] in designated for row in normal], dtype=int)
    masks = {name: np.array([owner_split[row["writer_id"]] == name for row in normal])
             for name in split}
    options = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
        "shallow_boosting": HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7,
                                                           l2_regularization=1.0, random_state=42),
    }
    predictions, validation = {}, {}
    for name, model in options.items():
        model.fit(features[masks["train"]], labels[masks["train"]])
        predictions[name] = model.predict_proba(features)[:, 1]
        validation[name] = float(roc_auc_score(labels[masks["val"]], predictions[name][masks["val"]]))
    selected = max(validation, key=validation.get)
    scores = predictions[selected]

    def summarize_split(name):
        indices = np.flatnonzero(masks[name])
        y, p = labels[indices], scores[indices]
        return {"n_signatures": len(y), "n_eligible": int(y.sum()),
                "auc": float(roc_auc_score(y, p)),
                "auc_writer_ci95": eligibility_auc_ci([normal[i] for i in indices], y, p),
                "average_precision": float(average_precision_score(y, p)),
                "balanced_accuracy_at_0_5": float(balanced_accuracy_score(y, p >= 0.5))}

    by_id = {row["sample_id"]: float(score) for row, score in zip(normal, scores, strict=True)}
    binary_by_id = {sample: int(sample in designated) for sample in by_id}
    eligible_count = lambda row: sum(binary_by_id[s] for s in row["candidate_ids"])
    result = {
        "selection": "Maximum validation NW eligibility AUROC; logistic first on an exact tie",
        "selected_model": selected, "validation_model_auc": validation,
        "feature_source": "dvsrc.baselines.global_features of each NW independently; no query or metadata",
        "tie_rule": "Expected Rank-1 under uniform tie-breaking",
        "bootstrap_replicates": BOOTSTRAPS,
        "eligibility": {name: summarize_split(name) for name in ("val", "test")},
        "rank_1": {}, "original_test_eligible_count_histograms": {},
    }
    for name, rows in (("original", pools["test"]), ("matched", matched["test"])):
        result["rank_1"][name] = {
            "candidate_signal": summarize_candidate_rank(rows, by_id),
            "index_rule": summarize_candidate_rank(rows, binary_by_id),
            "uniform": 0.2,
        }
    for subtype in COUNTS_PER_WRITER:
        counts = Counter(eligible_count(row) for row in pools["test"] if row["episode_type"] == subtype)
        result["original_test_eligible_count_histograms"][subtype] = dict(sorted(counts.items()))
    write_jsonl(out / "candidate_only" / "test_nw_scores.jsonl", (
        {"sample_id": normal[i]["sample_id"], "writer_id": normal[i]["writer_id"],
         "eligible": int(labels[i]), "score": float(scores[i])} for i in np.flatnonzero(masks["test"])
    ))
    atomic_json(out / "candidate_only" / "metrics.json", result)
    return result


@njit(nogil=True)
def dtw_accumulate(costs, window):
    n, m = costs.shape
    previous = np.full(m + 1, np.inf)
    current = np.full(m + 1, np.inf)
    previous[0] = 0.0
    for row in range(1, n + 1):
        start = max(1, row - window)
        end = min(m, row + window)
        current[start - 1] = np.inf
        for col in range(start, end + 1):
            current[col] = costs[row - 1, col - 1] + min(current[col - 1], previous[col], previous[col - 1])
        if end < m:
            current[end + 1] = np.inf
        previous, current = current, previous
    return previous[m] / (n + m)


def dtw_pair(pair, trajectories):
    a, b = (trajectories[sample] for sample in pair)
    n, m = len(a), len(b)
    window = max(abs(n - m), int(max(n, m) * 0.2))
    deltas_squared = np.square(a[:, None, :] - b[None, :, :])
    xy = np.sqrt(deltas_squared[:, :, :2].sum(axis=-1))
    multivariate = np.sqrt(deltas_squared.sum(axis=-1))
    return -dtw_accumulate(xy, window), -dtw_accumulate(multivariate, window)


def pair_key(first, second):
    return (first, second) if first < second else (second, first)


def distance_cache(store, pools, jobs):
    pairs = sorted({pair_key(row["query_id"], candidate)
                    for rows in pools for row in rows for candidate in row["candidate_ids"]})
    samples = sorted({sample for pair in pairs for sample in pair})
    trajectories = {sample: _trajectory(store.load_csv(sample)) for sample in samples}
    scorer = partial(dtw_pair, trajectories=trajectories)
    for i in np.linspace(0, len(pairs) - 1, 16).astype(int):
        pair = pairs[i]
        a, b = (trajectories[sample] for sample in pair)
        expected = [-dtw_distance(a[:, :2], b[:, :2]), -dtw_distance(a, b)]
        np.testing.assert_allclose(scorer(pair), expected, atol=1e-12, rtol=1e-12)
    print(f"DTW scoring {len(pairs)} unique unordered pairs across both pool variants", flush=True)
    cache = {}
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        for index, (pair, scores) in enumerate(zip(pairs, executor.map(scorer, pairs), strict=True), 1):
            cache[pair] = scores
            if index % 2500 == 0:
                print(f"DTW scored {index}/{len(pairs)} unique pairs", flush=True)
    return cache


def dtw_scores(rows, cache, channel):
    return np.array([[cache[pair_key(row["query_id"], candidate)][channel]
                      for candidate in row["candidate_ids"]] for row in rows])


def dtw_calibration(rows, scores):
    targets = np.array([row["target_index"] for row in rows])
    best_scores = scores.max(axis=1)
    best_ranks = scores.argmax(axis=1)
    thresholds = np.r_[np.nextafter(best_scores.max(), np.inf), np.unique(best_scores)[::-1]]
    accepted = best_scores[:, None] >= thresholds
    accuracy = np.mean(np.where(accepted, best_ranks[:, None], -1) == targets[:, None], axis=0)
    far = accepted[targets < 0].mean(axis=0)
    return {"joint_accuracy": float(thresholds[int(accuracy.argmax())]),
            **{f"far_{pct}pct": float(thresholds[np.flatnonzero(far <= pct / 100)[-1]])
               for pct in (1, 5, 10)}}


def summarize_dtw(rows, scores, thresholds):
    targets = np.array([row["target_index"] for row in rows])
    types = np.array([row["episode_type"] for row in rows])
    present = targets >= 0
    higher, tied = ranking_credit(scores[present], targets[present])
    rank1 = (higher == 0) / tied
    rank3 = np.clip(3 - higher, 0, tied) / tied
    mrr = np.array([np.mean(1 / np.arange(rank + 1, rank + tie + 1))
                    for rank, tie in zip(higher, tied, strict=True)])
    best = scores.max(axis=1)
    top = scores.argmax(axis=1)
    result = {"n": len(rows), "n_source_present": int(present.sum()),
              "rank_1": float(rank1.mean()), "rank_3": float(rank3.mean()), "mrr": float(mrr.mean()),
              "rank_1_writer_ci95": writer_mean_ci([row for row in rows if row["target_index"] >= 0], rank1),
              "source_existence_auroc": float(roc_auc_score(present, best)), "operating_points": {}}
    for name, threshold in thresholds.items():
        decisions = np.where(best >= threshold, top, -1)
        correct = decisions == targets
        groups = {}
        for subtype in COUNTS_PER_WRITER:
            subset = types == subtype
            groups[subtype] = {"n": int(subset.sum()), "correct": int((subset & correct).sum()),
                               "rejected": int((subset & (decisions < 0)).sum()),
                               "wrong_attribution": int((subset & (decisions >= 0) & ~correct).sum())}
        result["operating_points"][name] = {
            "threshold": threshold, "joint_accuracy": float(correct.mean()),
            "n_correct": int(correct.sum()), "joint_writer_ci95": writer_mean_ci(rows, correct),
            "pooled_far": float((decisions[~present] >= 0).mean()),
            "present_recovery": float(correct[present].mean()), "by_type": groups,
        }
    return result


def geometric_baseline(store, original, matched, jobs, out):
    pool_variants = {"original": original, "matched": matched}
    cache = distance_cache(store, [pools[split] for pools in pool_variants.values()
                                   for split in ("val", "test")], jobs)
    result = {
        "n_unique_pairs": len(cache), "trajectory": {"max_points": 512, "window_fraction": 0.2},
        "score": "Negative length-normalized DTW cost; reject when best score is below threshold",
        "selection": "Sweep distinct validation scores plus reject-all; maximize validation E0; prefer higher threshold on ties",
        "far_selection": "Lowest threshold meeting the validation pooled FAR target",
        "ties": "Uniform tie credit for ranking; first pool position for final DTW attribution on exact score ties",
        "bootstrap_replicates": BOOTSTRAPS, "protocols": {},
    }
    for variant, pools in pool_variants.items():
        result["protocols"][variant] = {}
        for channel, name in enumerate(("geometry_xy", "multivariate_xy_pressure_speed")):
            path = out / "dtw" / variant / name
            val = dtw_scores(pools["val"], cache, channel)
            thresholds = dtw_calibration(pools["val"], val)
            evaluations = {}
            for split, scores in (("val", val), ("test", dtw_scores(pools["test"], cache, channel))):
                rows = pools[split]
                evaluations[split] = summarize_dtw(rows, scores, thresholds)
                write_jsonl(path / f"{split}_scores.jsonl", (
                    {"episode_id": row["episode_id"], "candidate_scores": score.tolist()}
                    for row, score in zip(rows, scores, strict=True)
                ))
            result["protocols"][variant][name] = evaluations
            print(f"DTW {variant} {name}: E0={evaluations['test']['operating_points']['joint_accuracy']['joint_accuracy']:.4f}",
                  flush=True)
    atomic_json(out / "dtw" / "metrics.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    store = SignatureStore(args.dataset)
    split, pools = build_protocol(store, args.output)
    eligible = defaultdict(dict)
    for row in pools["train"] + pools["val"] + pools["test"]:
        if row["target_index"] >= 0:
            eligible[row["target_writer_id"]][int(row["reference_nw_index"])] = row["candidate_ids"][row["target_index"]]
    if len(eligible) != 79 or any(set(by_index) != {1, 2, 3, 4, 11, 12, 13, 14}
                                  for by_index in eligible.values()):
        raise ValueError("Unexpected designated-template set")
    designated = {sample for by_index in eligible.values() for sample in by_index.values()}
    matched = {}
    for name in ("val", "test"):
        matched[name] = matched_pools(pools[name], eligible, name)
        write_jsonl(args.output / "protocol" / f"{name}_matched.jsonl", matched[name])
    candidate_only(store, split, pools, matched, designated, args.output)
    print("Candidate-only complete", flush=True)
    geometric_baseline(store, pools, matched, args.jobs, args.output)
    print("All experiments complete", flush=True)


if __name__ == "__main__":
    main()
