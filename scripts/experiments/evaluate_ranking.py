"""Evaluate ranking and uncertainty on independent high-fidelity evaluation triples.

Reliability uses ten equal-width bins over the observed predicted sigma range.
ECE = sum_b (n_b / N) * abs(RMSE(u_hi - mu)_b - mean(sigma)_b).
Residuals use the mean utility prediction; ranking additionally reports the
configured uncertainty-penalized score. Training triples are rejected.
"""
from __future__ import annotations

from pcu_select.pipeline.provenance import launch_scope

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pcu_select.eval import metrics
from pcu_select.eval.metrics import ranking_k
from pcu_select.scorer.inference import InferenceConfig, ScorerInference

KEYS = ["sample_id", "peft_id", "task_id"]


def reliability(prediction, sigma, truth, *, bins=10):
    """Return per-bin empirical RMSE, mean predictive sigma, and weighted ECE."""
    prediction, sigma, truth = [np.asarray(x, dtype=np.float64) for x in (prediction, sigma, truth)]
    if (prediction.ndim != 1 or prediction.shape != sigma.shape or prediction.shape != truth.shape
            or len(prediction) == 0 or bins < 1):
        raise ValueError("reliability needs aligned nonempty vectors and a positive bin count")
    if not all(np.isfinite(x).all() for x in (prediction, sigma, truth)) or (sigma < 0).any():
        raise ValueError("reliability inputs must be finite with nonnegative sigma")
    edges = np.linspace(sigma.min(), sigma.max(), bins + 1)
    assignments = (np.zeros(len(sigma), dtype=int) if sigma.min() == sigma.max()
                   else np.minimum(np.searchsorted(edges, sigma, side="right") - 1, bins - 1))
    rows, ece = [], 0.0
    for index in range(bins):
        mask = assignments == index
        count = int(mask.sum())
        rmse = float(np.sqrt(np.mean((truth[mask] - prediction[mask]) ** 2))) if count else None
        mean_sigma = float(sigma[mask].mean()) if count else None
        contribution = count / len(sigma) * abs(rmse - mean_sigma) if count else 0.0
        ece += contribution
        rows.append({"bin": index, "sigma_lower": float(edges[index]),
                     "sigma_upper": float(edges[index + 1]), "count": count,
                     "mean_sigma": mean_sigma, "rmse": rmse,
                     "weight": count / len(sigma), "ece_contribution": contribution})
    return pd.DataFrame(rows), float(ece)


def validate_independent(labels, training):
    for name, frame in (("evaluation", labels), ("training", training)):
        missing = set(KEYS + ["u_hi"]) - set(frame.columns)
        if missing:
            raise ValueError(f"{name} labels lack columns: {sorted(missing)}")
        if frame[KEYS].isna().any().any():
            raise ValueError(f"{name} labels contain missing triple IDs")
    if labels.empty or labels.duplicated(KEYS).any():
        raise ValueError("evaluation labels must contain nonempty unique aggregated triples")
    if not np.isfinite(labels.u_hi.to_numpy(dtype=float)).all():
        raise ValueError("evaluation utilities must be finite")
    overlap = pd.MultiIndex.from_frame(labels[KEYS]).intersection(pd.MultiIndex.from_frame(training[KEYS]))
    if len(overlap):
        raise ValueError(f"evaluation overlaps {len(overlap)} training high-fidelity triples")


def _finite_json(value):
    if isinstance(value, dict):
        return {k: _finite_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def evaluate(*, workdir, output_dir, labels_path=None, training_path=None, scorer_path=None,
             device="cpu", batch_size=4096, bins=10, k=None, top_fraction=.1, n_pairs=5000, seed=0,
             lambda_unc=.2, plot=False):
    workdir, output_dir = Path(workdir), Path(output_dir)
    labels_path = Path(labels_path or workdir / "labels/hi_eval.parquet")
    training_path = Path(training_path or workdir / "labels/hi_fidelity.parquet")
    scorer_path = Path(scorer_path or workdir / "scorer/ckpt_b.pt")
    if labels_path.resolve() == training_path.resolve():
        raise ValueError("evaluation labels must be separate from training labels")
    if n_pairs < 1 or batch_size < 1 or not np.isfinite(lambda_unc) or lambda_unc < 0:
        raise ValueError("n_pairs/batch_size must be positive and lambda_unc finite nonnegative")
    labels, training = pd.read_parquet(labels_path), pd.read_parquet(training_path)
    validate_independent(labels, training)
    labels = labels.sort_values(KEYS).reset_index(drop=True)
    for _, group in labels.groupby(["peft_id", "task_id"]):
        ranking_k(len(group), k=k, top_fraction=top_fraction)
    ids = labels.sample_id.unique().tolist()
    table = pq.read_table(workdir / "features/sample_features.parquet",
                          columns=["sample_id", "e_x_joint", "d_x", "a_x"],
                          filters=[("sample_id", "in", ids)])
    features = {r["sample_id"]: np.concatenate([r["e_x_joint"], r["d_x"], r["a_x"]]).astype(np.float32)
                for r in table.to_pylist()}
    missing = set(ids) - set(features)
    if missing:
        raise ValueError(f"missing cached features for {len(missing)} evaluation samples")
    scorer = ScorerInference(scorer_path, cfg=InferenceConfig(device=device, batch_size=batch_size))
    ranking_rows, predictions, per_group_reliability = [], [], []
    for (peft_id, task_id), group in labels.groupby(["peft_id", "task_id"], sort=True):
        group_k = ranking_k(len(group), k=k, top_fraction=top_fraction)
        zx = np.stack([features[s] for s in group.sample_id])
        zp = np.load(workdir / "peft" / f"z_p_{peft_id}.npy").astype(np.float32).reshape(1, -1)
        zt = np.load(workdir / "task" / f"z_t_{task_id}.npy").astype(np.float32).reshape(1, -1)
        mu, sigma = scorer.score(zx, zp, zt)
        truth = group.u_hi.to_numpy(dtype=float)
        score = mu - lambda_unc * sigma
        bins_frame, ece = reliability(mu, sigma, truth, bins=bins)
        bins_frame.insert(0, "task_id", task_id)
        bins_frame.insert(0, "peft_id", peft_id)
        per_group_reliability.append(bins_frame)
        for kind, predicted in (("mu", mu), ("mu_minus_lambda_sigma", score)):
            ranking_rows.append({"peft_id": peft_id, "task_id": task_id, "score": kind,
                                 "n": len(group), "k": group_k, "k_fraction": group_k / len(group),
                                 "spearman": metrics.spearman(predicted, truth),
                                 "kendall_tau": metrics.kendall_tau(predicted, truth),
                                 "ndcg": metrics.ndcg_at_k(predicted, truth, group_k),
                                 "topk_hit_rate": metrics.topk_hit_rate(predicted, truth, group_k),
                                 "pairwise_acc": metrics.pairwise_acc(predicted, truth, n_pairs=n_pairs, seed=seed),
                                 "uncertainty_ece": ece})
        prediction_rows = group[KEYS + ["u_hi"]].copy()
        prediction_rows["mu"], prediction_rows["sigma"], prediction_rows["score"] = mu, sigma, score
        predictions.append(prediction_rows)
    predictions_frame = pd.concat(predictions, ignore_index=True)
    global_bins, ece = reliability(predictions_frame.mu, predictions_frame.sigma,
                                   predictions_frame.u_hi, bins=bins)
    ranking_frame = pd.DataFrame(ranking_rows)
    metric_columns = ["spearman", "kendall_tau", "ndcg", "topk_hit_rate", "pairwise_acc"]
    summary = {"schema_version": 1, "labels": str(labels_path.resolve()),
               "labels_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(),
               "training_labels": str(training_path.resolve()), "training_overlap_triples": 0,
               "scorer": str(scorer_path.resolve()),
               "scorer_sha256": hashlib.sha256(scorer_path.read_bytes()).hexdigest(),
               "n_triples": len(labels), "n_conditions": len(predictions),
               "lambda_unc": lambda_unc, "k": k,
               "top_fraction": top_fraction if k is None else None,
               "k_policy": "absolute" if k is not None else "ceil_fraction_capped_below_n",
               "pairwise_pairs": n_pairs, "seed": seed,
               "ece": ece, "ece_definition": "sum_b n_b/N * abs(RMSE(u_hi-mu)_b - mean(sigma)_b)",
               "binning": "equal width over observed predicted sigma; empty bins have zero weight",
               "bins": bins, "reliability": global_bins.to_dict("records"),
               "ranking": ranking_rows,
               "macro_ranking": ranking_frame.groupby("score")[metric_columns].mean().to_dict("index")}
    output_dir.mkdir(parents=True, exist_ok=True)
    ranking_frame.to_csv(output_dir / "ranking.csv", index=False)
    predictions_frame.to_csv(output_dir / "predictions.csv", index=False)
    global_bins.to_csv(output_dir / "reliability.csv", index=False)
    pd.concat(per_group_reliability, ignore_index=True).to_csv(output_dir / "reliability_by_condition.csv", index=False)
    (output_dir / "evaluation.json").write_text(json.dumps(_finite_json(summary), indent=2, allow_nan=False))
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        nonempty = global_bins[global_bins["count"] > 0]
        upper = max(nonempty.mean_sigma.max(), nonempty.rmse.max(), 1e-8) * 1.05
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot([0, upper], [0, upper], linestyle="--", color="gray", label="Calibrated")
        ax.plot(nonempty.mean_sigma, nonempty.rmse, marker="o", label=f"ECE = {ece:.4f}")
        ax.set(xlabel="Mean predicted standard deviation", ylabel="Observed utility RMSE",
               title="Held-out uncertainty reliability", xlim=(0, upper), ylim=(0, upper))
        ax.legend()
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(output_dir / f"reliability.{suffix}", dpi=180)
        plt.close(fig)
    return _finite_json(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--labels", type=Path, default=None, help="Independent aggregated labels; default labels/hi_eval.parquet.")
    parser.add_argument("--training-labels", type=Path, default=None, help="Used only to reject evaluation/training triple overlap.")
    parser.add_argument("--scorer", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--bins", type=int, default=10)
    cutoff = parser.add_mutually_exclusive_group()
    cutoff.add_argument("--k", type=int, default=None,
                        help="Absolute cutoff; every condition must have n > k.")
    cutoff.add_argument("--top-fraction", type=float, default=.1,
                        help="Top fraction per condition (default 0.1); logs actual n and k.")
    parser.add_argument("--n-pairs", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lambda-unc", type=float, default=.2)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    with launch_scope(args.workdir, entrypoint=__file__, arguments=vars(args)):
        output = args.output_dir or args.workdir / "results/ranking"
        report = evaluate(workdir=args.workdir, output_dir=output, labels_path=args.labels,
                          training_path=args.training_labels, scorer_path=args.scorer, device=args.device,
                          batch_size=args.batch_size, bins=args.bins, k=args.k,
                          top_fraction=args.top_fraction, n_pairs=args.n_pairs,
                          seed=args.seed, lambda_unc=args.lambda_unc, plot=args.plot)
        print(f"Evaluated {report['n_triples']} held-out triples; ECE={report['ece']:.6f}; {output / 'evaluation.json'}")


if __name__ == "__main__":
    main()
