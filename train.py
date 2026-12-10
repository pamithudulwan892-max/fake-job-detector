# trains the fake job ad model and tests it two ways:
#   random split  = what most tutorials do
#   grouped split = all ads from one company / campaign stay on the same side, so the test is really new
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline

from prep import dedupe, load, make_groups

SEED = 42
HIGH_PRECISION = 0.75  # "high risk" in the app: about 3 in 4 flagged ads should really be fake
ROOT = Path(__file__).parent


def tfidf(**kw):
    return TfidfVectorizer(sublinear_tf=True, min_df=3, max_df=0.8, ngram_range=(1, 2), max_features=40000,
                           dtype=np.float32, **kw)


def logreg(alpha):
    return LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=2000)


MODELS = {
    "Logistic regression": lambda: make_pipeline(tfidf(), logreg(0.1)),
    "Logistic regression (more regularised)": lambda: make_pipeline(tfidf(), logreg(1.0)),
    "Naive Bayes": lambda: make_pipeline(tfidf(), ComplementNB(alpha=0.1)),
    "Random forest on SVD": lambda: make_pipeline(
        tfidf(), TruncatedSVD(100, random_state=SEED),
        RandomForestClassifier(300, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=-1,
                               random_state=SEED)),
}


def oof(make, X, y, splits):
    p, fold = np.zeros(len(y)), np.zeros(len(y), int)
    for k, (a, b) in enumerate(splits):
        p[b] = make().fit(X[a], y[a]).predict_proba(X[b])[:, 1]
        fold[b] = k
    return p, fold


def fold_scores(y, p, fold):
    rows = []
    for k in range(5):
        m = fold == k
        q = p[m] >= 0.5
        rows.append([average_precision_score(y[m], p[m]), roc_auc_score(y[m], p[m]), precision_score(y[m], q),
                     recall_score(y[m], q), accuracy_score(y[m], q)])
    mean, sd = np.mean(rows, 0), np.std(rows, 0)
    out = {n: round(float(v), 3) for n, v in zip(["pr_auc", "roc_auc", "precision", "recall", "accuracy"], mean)}
    out["pr_auc_sd"] = round(float(sd[0]), 3)
    out["pr_auc_per_fold"] = [round(float(r[0]), 3) for r in rows]
    return out


def pick_threshold(y, p, precision):
    prec, rec, thr = precision_recall_curve(y, p)
    ok = np.where(prec[:-1] >= precision)[0]
    return float(thr[ok[np.argmax(rec[ok])]])


def main():
    raw = load()
    df = dedupe(raw)
    g = make_groups(df)
    X, y = df["text"].to_numpy(dtype=object), df["fraudulent"].to_numpy()
    Xr, yr = raw["text"].to_numpy(dtype=object), raw["fraudulent"].to_numpy()
    res = {"rows_raw": len(raw), "fake_raw": int(yr.sum()), "rows": len(df), "fake": int(y.sum()),
           "groups": int(g.max() + 1), "fake_groups": int(len(set(g[y == 1])))}

    grouped = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, g))
    rand = lambda A, b: list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(A, b))
    base = MODELS["Logistic regression"]

    res["split_test"] = {}
    for name, A, b, sp in [("Random split, raw data", Xr, yr, rand(Xr, yr)),
                           ("Random split, copies removed", X, y, rand(X, y)),
                           ("Split by company", X, y, grouped)]:
        res["split_test"][name] = fold_scores(b, *oof(base, A, b, sp))
        print(name, res["split_test"][name], flush=True)

    res["models"], preds = {}, {}
    for name, make in MODELS.items():
        preds[name] = oof(make, X, y, grouped)
        res["models"][name] = fold_scores(y, *preds[name])
        print(name, res["models"][name], flush=True)
    best = max(res["models"], key=lambda n: res["models"][n]["pr_auc"])
    res["best_model"] = best
    p, fold = preds[best]

    # the threshold for each fold is picked on the other four folds, then applied to it
    flag = np.zeros(len(y), bool)
    for k in range(5):
        m = fold == k
        flag[m] = p[m] >= pick_threshold(y[~m], p[~m], HIGH_PRECISION)
    res["high_risk_cv"] = {"flagged": int(flag.sum()), "fake_caught": int((flag & (y == 1)).sum()),
                           "precision": round(float(precision_score(y, flag)), 3),
                           "recall": round(float(recall_score(y, flag)), 3)}
    res["threshold_high"] = round(pick_threshold(y, p, HIGH_PRECISION), 3)
    # "check carefully" = scores above what 95% of real ads get
    res["threshold_medium"] = round(float(np.quantile(p[y == 0], 0.95)), 3)
    med = p >= res["threshold_medium"]
    res["medium_or_high_cv"] = {"precision": round(float(precision_score(y, med)), 3),
                                "recall": round(float(recall_score(y, med)), 3)}
    res["always_real_accuracy"] = round(float((y == 0).mean()), 3)

    model = MODELS[best]().fit(X, y)
    (ROOT / "model").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "model" / "model.joblib", compress=3)
    (ROOT / "model" / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in res if k not in ("models", "split_test")}, indent=1))
    charts(res, model, y, preds[best][0])


def charts(res, model, y, p):
    (ROOT / "assets").mkdir(exist_ok=True)
    s = res["split_test"]
    labels = ["Random split\n(raw data)", "Random split\n(copies removed)", "Split by company\n(all new companies)"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for off, key, name, col in [(-0.2, "accuracy", "Accuracy", "#B8C0CC"), (0.2, "recall", "Fake ads caught", "#C8553D")]:
        bars = ax.bar(np.arange(3) + off, [s[k][key] * 100 for k in s], 0.38, label=name, color=col)
        ax.bar_label(bars, fmt="%.0f%%")
    ax.set_xticks(range(3), labels)
    ax.set_ylim(0, 115)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.set_title("Same model, three ways to test it", loc="left", weight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / "split_test.png", dpi=150)

    if hasattr(model[-1], "coef_"):
        names, coef = model[0].get_feature_names_out(), model[-1].coef_[0]
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        for ax, idx, title, col in [(axes[0], np.argsort(coef)[-15:], "Pushes towards fake", "#C8553D"),
                                    (axes[1], np.argsort(coef)[:15][::-1], "Pushes towards real", "#3A7D6B")]:
            ax.barh([names[i] for i in idx], np.abs(coef[idx]), color=col)
            ax.set_title(title, loc="left")
            ax.set_xticks([])
            ax.spines[["top", "right", "bottom"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(ROOT / "assets" / "top_words.png", dpi=150)

    prec, rec, _ = precision_recall_curve(y, p)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(rec, prec, color="#C8553D")
    ax.axhline(y.mean(), color="#999", ls="--", lw=1)
    ax.text(0.99, y.mean() + 0.015, "guessing", ha="right", color="#777", fontsize=9)
    ax.set(xlabel="Share of fake ads caught (recall)", ylabel="Share of flagged ads that are fake (precision)", ylim=(0, 1.02))
    ax.set_title("Precision and recall, split by company", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / "precision_recall.png", dpi=150)


if __name__ == "__main__":
    main()
