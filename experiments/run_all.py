"""Reproduce every number in the README.

    python experiments/run_all.py            # all stages
    python experiments/run_all.py --skip-train

Writes experiments/results.json and experiments/*.png.
Stages: retrieval ablations -> embedding fine-tune -> reranker -> answerability classifier.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from kcrag.answerability import FEATURES
from kcrag.chunk import contextualize
from kcrag.evaluate import bootstrap_ci, evaluate, load_questions
from kcrag.finetune import FinetuneConfig, mine_hard_negatives, train
from kcrag.rerank import Reranker
from kcrag.retrieve import DenseIndex, Retriever

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments"
logging.disable(logging.WARNING)


def retrieval_row(name, search, qs):
    m, pq = evaluate(search, qs)
    lo, hi = bootstrap_ci([p["rank"] for p in pq])
    print(f"{name:28s} {m}  R@5 95% CI [{lo}, {hi}]", flush=True)
    return {"name": name, **m, "recall@5_ci": [lo, hi]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--only-answerability", action="store_true",
                    help="reuse retrieval rows from results.json; rerun only the classifier stage")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    qs = load_questions(ROOT / "eval/questions.jsonl")
    base = Retriever.load(ROOT / "data/index")
    chunks = base.chunks
    results: dict = {"retrieval": []}
    R = results["retrieval"]
    if args.only_answerability:
        results = json.loads((OUT / "results.json").read_text())
        results["answerability"] = answerability_stage()
        (OUT / "results.json").write_text(json.dumps(results, indent=2))
        plot(results)
        print(json.dumps({k: v for k, v in results["answerability"].items()}, indent=2))
        return

    # 1) retrieval ablations ------------------------------------------------------------------
    for mode in ("bm25", "dense", "hybrid"):
        R.append(retrieval_row(f"{mode} (base bge-small)",
                               lambda q, k, m=mode: [h.chunk for h in base.search(q, k, m)], qs))

    # 2) fine-tuned embeddings ------------------------------------------------------------------
    pairs = [json.loads(x) for x in (ROOT / "data/train/synthetic_queries.jsonl").open()]
    cfg = FinetuneConfig(epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                         output_dir=str(ROOT / "models/bge-small-kc"))
    if not args.skip_train:
        t = time.time()
        triplets = mine_hard_negatives(pairs, chunks, base.dense)
        train(triplets, chunks, cfg)
        results["finetune"] = {"pairs": len(pairs), "triplets": len(triplets),
                               "train_seconds": round(time.time() - t), "config": cfg.__dict__}
    ft_dense = DenseIndex(cfg.output_dir).build([contextualize(c) for c in chunks])
    ft = Retriever(chunks, base.bm25, ft_dense)
    for mode in ("dense", "hybrid"):
        R.append(retrieval_row(f"{mode} (fine-tuned)",
                               lambda q, k, m=mode: [h.chunk for h in ft.search(q, k, m)], qs))

    # 3) reranker ------------------------------------------------------------------------------
    rr = Reranker()
    best = ft if R[-1]["recall@5"] >= R[2]["recall@5"] else base
    best_name = "fine-tuned" if best is ft else "base"
    R.append(retrieval_row(f"hybrid ({best_name}) + rerank",
                           lambda q, k: [h.chunk for h in rr.rerank(q, best.search(q, 30), k)], qs))

    # 4) answerability classifier -------------------------------------------------------------
    results["answerability"] = answerability_stage()
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    plot(results)
    print(json.dumps(results["answerability"], indent=2))


def answerability_stage():
    """Features are cached in experiments/answerability_features.npz (scoring is the slow part).

    Label = 1 if the question is about the corpus (synthetic doc2query questions, hand-written
    answerable questions), 0 if it is out of scope (perturbed synthetic questions, hand-written
    unanswerable questions). Train on synthetic, test on the hand-written set.
    """
    cache = OUT / "answerability_features.npz"
    if not cache.exists():  # scored in a separate process; see answerability_features.py
        import subprocess
        import sys

        subprocess.run([sys.executable, str(OUT / "answerability_features.py")], check=True)
    z = np.load(cache)
    X, y, Xte, yte = z["X"], z["y"], z["Xte"], z["yte"]
    out, models = fit_classifiers(X, y, Xte, yte)
    import joblib

    best = max(("logreg", "lightgbm"), key=lambda m: out[m]["auc"])
    joblib.dump(models[best], ROOT / "src/kcrag/answerability.joblib")
    out["deployed_model"] = best
    return out


def fit_classifiers(X, y, Xte, yte):
    yte_ans = yte
    import lightgbm as lgb
    from sklearn.calibration import CalibratedClassifierCV, calibration_curve
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, precision_recall_fscore_support, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    models = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
        "lightgbm": CalibratedClassifierCV(
            lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                               subsample=0.8, colsample_bytree=0.8, verbose=-1, random_state=0),
            method="isotonic", cv=5),
    }
    out = {"n_train": int(len(y)), "train_pos_rate": round(float(y.mean()), 3),
           "n_test": int(len(yte)), "test_pos_rate": round(float(yte.mean()), 3)}
    for name, m in models.items():
        m.fit(X, y)
        p = m.predict_proba(Xte)[:, 1]
        pred = (p >= 0.5).astype(int)
        # "abstain" = predict 0. Precision/recall of abstention on truly unanswerable questions:
        abst = 1 - pred
        unans = 1 - yte_ans
        pa, ra, fa, _ = precision_recall_fscore_support(unans, abst, average="binary", zero_division=0)
        pr, rc, f1, _ = precision_recall_fscore_support(yte, pred, average="binary", zero_division=0)
        frac_true, frac_pred = calibration_curve(yte, p, n_bins=5, strategy="quantile")
        out[name] = {
            "auc": round(roc_auc_score(yte, p), 4), "brier": round(brier_score_loss(yte, p), 4),
            "answer_precision": round(pr, 4), "answer_recall": round(rc, 4), "answer_f1": round(f1, 4),
            "abstain_precision_on_unanswerable": round(pa, 4),
            "abstain_recall_on_unanswerable": round(ra, 4),
            "answered_unanswerable": int(((pred == 1) & (unans == 1)).sum()),
            "unanswerable_total": int(unans.sum()),
            "wrongly_abstained_answerable": int(((pred == 0) & (yte_ans == 1)).sum()),
            "calibration": {"pred": [round(float(v), 3) for v in frac_pred],
                            "true": [round(float(v), 3) for v in frac_true]},
        }
    lr = models["logreg"][-1]
    coefs = zip(FEATURES, [round(float(c), 3) for c in lr.coef_[0]], strict=True)
    out["logreg_coefficients"] = dict(sorted(coefs, key=lambda t: -abs(t[1])))
    return out, models


def plot(results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = results["retrieval"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    pretty = {"bm25 (base bge-small)": "BM25", "dense (base bge-small)": "Dense (bge-small)",
              "hybrid (base bge-small)": "Hybrid (RRF)", "dense (fine-tuned)": "Dense (fine-tune run 1)",
              "hybrid (fine-tuned)": "Hybrid (fine-tune run 1)"}
    names = [pretty.get(r["name"], r["name"].replace("hybrid (base) + rerank", "Hybrid + rerank"))
             for r in rows]
    vals = [r["recall@5"] for r in rows]
    lo = [v - r["recall@5_ci"][0] for v, r in zip(vals, rows, strict=True)]
    hi = [r["recall@5_ci"][1] - v for v, r in zip(vals, rows, strict=True)]
    err = [lo, hi]
    ax.barh(names, vals, xerr=err, color="#4C78A8", capsize=3)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Recall@5 on 88 hand-labeled questions (95% bootstrap CI)")
    for i, v in enumerate(vals):
        ax.text(0.02, i, f"{v:.2f}", va="center", fontsize=9, color="white", fontweight="bold")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUT / "retrieval_ablation.png", dpi=150)

    a = results["answerability"]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    for name in ("logreg", "lightgbm"):
        c = a[name]["calibration"]
        ax.plot(c["pred"], c["true"], "o-", label=f"{name} (Brier {a[name]['brier']})")
    ax.set_xlabel("Predicted P(answerable)")
    ax.set_ylabel("Observed frequency")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "answerability_calibration.png", dpi=150)


if __name__ == "__main__":
    main()
