"""
AdaBoost (decision-stump weak learners) for UCI Default of Credit Card Clients.

Run from the project folder (needs data/credit_default.csv):
    python adaboost.py

Uses the SAME stratified 60/20/20 split (seed 42) as logreg_baseline.py. The test set
is never touched. Hyperparameters are chosen by 5-fold CV ROC-AUC on the training set;
the decision threshold is chosen from out-of-fold training predictions; validation is
used only to report results.

If results/logreg_model.joblib exists (from logreg_baseline.py) the logistic regression
is added to the ROC/PR comparison.

Outputs: figures/adaboost_*.png, results/adaboost_*.csv, results/adaboost_model.joblib
Runtime: a few minutes on 18,000 training rows (set QUICK = True for a fast test run).
"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import Parallel, delayed
from sklearn.ensemble import AdaBoostClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
QUICK = False
DATA = Path("data/credit_default.csv")
FIG, RES = Path("figures"), Path("results")
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

MAX_N = 100 if QUICK else 400
DEPTHS = [1, 2] if QUICK else [1, 2, 3]
LRS = [0.5, 1.0] if QUICK else [0.1, 0.5, 1.0]
CHECKPOINTS = sorted({1, 5, *range(10, MAX_N + 1, 10)})


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close()


# ------------------------------------------------------------------ data
def load_and_split():
    df = pd.read_csv(DATA)
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    X, y = df.drop(columns="default"), df["default"]
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=SEED)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)
    return X_tr, X_val, X_te, y_tr, y_val, y_te


def evaluate(model, X, y, threshold=0.5, name=""):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {"model": name, "threshold": round(float(threshold), 4),
            "accuracy": accuracy_score(y, pred), "roc_auc": roc_auc_score(y, proba),
            "pr_auc": average_precision_score(y, proba),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred)}


def best_f1_threshold(y_true, proba):
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[np.argmax(f1[:-1])])


def make_model(depth=1, n=50, lr=1.0):
    # NOTE: scikit-learn >= 1.2 uses `estimator=` (older versions: `base_estimator=`).
    return AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=depth, random_state=SEED),
        n_estimators=n, learning_rate=lr, random_state=SEED)


X_tr, X_val, X_te, y_tr, y_val, y_te = load_and_split()
print("=" * 70, "\nSPLITS\n" + "=" * 70)
for n, yy in [("train", y_tr), ("val", y_val), ("test (held out)", y_te)]:
    print(f"{n:16s} n={len(yy):6d}  default rate={yy.mean():.3f}")
results = []

# ------------------------------------------ 1. initial approach: defaults
print("\n" + "=" * 70, "\nINITIAL APPROACH: stumps, 50 estimators, learning rate 1.0\n" + "=" * 70)
init = make_model(1, 50, 1.0).fit(X_tr, y_tr)
results += [evaluate(init, X_tr, y_tr, 0.5, "AdaBoost initial @0.5 (train)"),
            evaluate(init, X_val, y_val, 0.5, "AdaBoost initial @0.5 (val)")]
print(pd.DataFrame(results).round(3).to_string(index=False))

# ---------- 2. CV grid: depth x learning rate, ROC-AUC vs number of stages
print("\n" + "=" * 70, f"\nCV GRID (5-fold, up to {MAX_N} estimators)\n" + "=" * 70)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
folds = list(cv.split(X_tr, y_tr))


def staged_cv_auc(depth, lr, tr_idx, va_idx):
    m = make_model(depth, MAX_N, lr).fit(X_tr.iloc[tr_idx], y_tr.iloc[tr_idx])
    yv = y_tr.iloc[va_idx]
    out = {}
    for i, p in enumerate(m.staged_predict_proba(X_tr.iloc[va_idx]), start=1):
        if i in CHECKPOINTS:
            out[i] = roc_auc_score(yv, p[:, 1])
    return [out[c] for c in CHECKPOINTS]


configs = [(d, lr) for d in DEPTHS for lr in LRS]
jobs = [(d, lr, k) for (d, lr) in configs for k in range(5)]
out = Parallel(n_jobs=-1)(delayed(staged_cv_auc)(d, lr, *folds[k]) for d, lr, k in jobs)

rows, curves = [], {}
for ci, (d, lr) in enumerate(configs):
    arr = np.array(out[ci * 5:(ci + 1) * 5])          # folds x checkpoints
    mean, std = arr.mean(0), arr.std(0)
    curves[(d, lr)] = (mean, std)
    j = int(np.argmax(mean))
    rows.append({"depth": d, "lr": lr, "best_n": CHECKPOINTS[j],
                 "cv_auc": mean[j], "cv_std": std[j]})
grid = pd.DataFrame(rows).sort_values("cv_auc", ascending=False)
grid.to_csv(RES / "adaboost_cv_grid.csv", index=False)
print(grid.round(4).to_string(index=False))

# Choose the simplest config within 0.001 AUC of the best (low depth, then few stages)
top = grid["cv_auc"].max()
cand = grid[grid["cv_auc"] >= top - 1e-3].sort_values(["depth", "best_n", "lr"])
best = cand.iloc[0]
depth, lr, n_est = int(best["depth"]), float(best["lr"]), int(best["best_n"])
print(f"\nChosen: depth={depth}, learning_rate={lr}, n_estimators={n_est} "
      f"(CV AUC {best['cv_auc']:.4f}; best in grid {top:.4f})")

fig, ax = plt.subplots(figsize=(8, 5))
colors = dict(zip(DEPTHS, sns.color_palette("deep", len(DEPTHS))))
styles = dict(zip(LRS, ["-", "--", ":"][:len(LRS)]))
for (d, l), (mean, std) in curves.items():
    ax.plot(CHECKPOINTS, mean, color=colors[d], ls=styles[l], label=f"depth {d}, lr {l}")
ax.set(xlabel="number of estimators", ylabel="CV ROC-AUC",
       title="AdaBoost: 5-fold CV ROC-AUC vs boosting rounds")
ax.legend(fontsize=8, ncol=2); save("adaboost_cv_grid")

# ---------------------------- 3. final model, threshold, class weighting
model = make_model(depth, n_est, lr).fit(X_tr, y_tr)
oof = cross_val_predict(make_model(depth, n_est, lr), X_tr, y_tr, cv=cv,
                        method="predict_proba", n_jobs=-1)[:, 1]
thr = best_f1_threshold(y_tr, oof)
print(f"F1-optimal threshold (out-of-fold train predictions): {thr:.3f}")

bal = make_model(depth, n_est, lr).fit(X_tr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr))
results += [
    evaluate(model, X_tr, y_tr, 0.5, "AdaBoost tuned @0.5 (train)"),
    evaluate(model, X_val, y_val, 0.5, "AdaBoost tuned @0.5 (val)"),
    evaluate(model, X_val, y_val, thr, "AdaBoost tuned thr (val)"),
    evaluate(bal, X_tr, y_tr, 0.5, "AdaBoost balanced weights (train)"),
    evaluate(bal, X_val, y_val, 0.5, "AdaBoost balanced weights (val)"),
]
res = pd.DataFrame(results)
res.to_csv(RES / "adaboost_results.csv", index=False)
print("\n" + "=" * 70, "\nRESULTS (train / validation)\n" + "=" * 70)
print(res.round(3).to_string(index=False))

# ---------------- 4. train vs validation error / AUC across boosting rounds
long = make_model(depth, MAX_N, lr).fit(X_tr, y_tr)
stages = list(range(1, MAX_N + 1))
tr_err, va_err, tr_auc, va_auc = [], [], [], []
for ptr, pva in zip(long.staged_predict_proba(X_tr), long.staged_predict_proba(X_val)):
    tr_err.append(np.mean((ptr[:, 1] >= 0.5) != y_tr)); va_err.append(np.mean((pva[:, 1] >= 0.5) != y_val))
    tr_auc.append(roc_auc_score(y_tr, ptr[:, 1])); va_auc.append(roc_auc_score(y_val, pva[:, 1]))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(stages, tr_err, label="train"); ax[0].plot(stages, va_err, label="validation")
ax[0].axhline(y_val.mean(), color="k", ls="--", lw=1, label="majority-class error")
ax[0].set(xlabel="number of estimators", ylabel="error rate (threshold 0.5)", title="Error vs boosting rounds")
ax[1].plot(stages, tr_auc, label="train"); ax[1].plot(stages, va_auc, label="validation")
ax[1].axvline(n_est, color="gray", ls="--", lw=1, label=f"chosen n={n_est}")
ax[1].set(xlabel="number of estimators", ylabel="ROC-AUC", title="ROC-AUC vs boosting rounds")
ax[0].legend(); ax[1].legend(); save("adaboost_error_vs_estimators")

# ------------------- 5. what boosting does: weak-learner error and weight
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(model.estimator_errors_); ax[0].axhline(0.5, color="k", ls="--", lw=1)
ax[0].set(xlabel="boosting round m", ylabel="weighted error ε_m", title="Weak-learner weighted error")
ax[1].plot(model.estimator_weights_)
ax[1].set(xlabel="boosting round m", ylabel="estimator weight α_m", title="Weak-learner weight in ensemble")
save("adaboost_estimator_errors_weights")

# ------------------------------------------------- 6. ROC / PR comparison
p_ada = model.predict_proba(X_val)[:, 1]
curves_pr = [("AdaBoost", p_ada)]
lr_path = RES / "logreg_model.joblib"
if lr_path.exists():
    lr_bundle = joblib.load(lr_path)
    curves_pr.append(("Logistic regression", lr_bundle["model"].predict_proba(X_val)[:, 1]))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for lab, p in curves_pr:
    fpr, tpr, _ = roc_curve(y_val, p)
    ax[0].plot(fpr, tpr, label=f"{lab} (AUC={roc_auc_score(y_val, p):.3f})")
    pr, rc, _ = precision_recall_curve(y_val, p)
    ax[1].plot(rc, pr, label=f"{lab} (AP={average_precision_score(y_val, p):.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=1)
ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (validation)")
ax[1].axhline(y_val.mean(), color="k", ls="--", lw=1)
ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall (validation)")
ax[0].legend(); ax[1].legend(); save("adaboost_roc_pr")

# ---------------------------------------------------- 7. confusion matrices
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, t, title in [(ax[0], 0.5, "threshold = 0.5"), (ax[1], thr, f"threshold = {thr:.2f} (F1-tuned)")]:
    sns.heatmap(confusion_matrix(y_val, p_ada >= t), annot=True, fmt="d", cmap="Blues", cbar=False, ax=a,
                xticklabels=["no default", "default"], yticklabels=["no default", "default"])
    a.set(xlabel="predicted", ylabel="actual", title=f"AdaBoost, validation, {title}")
save("adaboost_confusion")

# ------------------------------------------------- 8. feature importance
imp = pd.Series(model.feature_importances_, index=X_tr.columns)
perm = permutation_importance(model, X_val, y_val, scoring="roc_auc", n_repeats=5,
                              random_state=SEED, n_jobs=-1)
perm_s = pd.Series(perm.importances_mean, index=X_tr.columns)
fig, ax = plt.subplots(1, 2, figsize=(12, 6))
imp.sort_values().tail(15).plot(kind="barh", ax=ax[0], title="Impurity-based importance")
perm_s.sort_values().tail(15).plot(kind="barh", ax=ax[1], xerr=pd.Series(perm.importances_std, index=X_tr.columns)[perm_s.sort_values().tail(15).index],
                                   title="Permutation importance (drop in val ROC-AUC)")
save("adaboost_feature_importance")
print("\n" + "=" * 70, "\nTOP FEATURES\n" + "=" * 70)
print(pd.DataFrame({"impurity": imp, "permutation_auc_drop": perm_s})
      .sort_values("permutation_auc_drop", ascending=False).head(10).round(4).to_string())

# --------------------------------------------------------------- save
joblib.dump({"model": model, "threshold": thr, "depth": depth, "lr": lr, "n_estimators": n_est},
            RES / "adaboost_model.joblib")
json.dump({"depth": depth, "learning_rate": lr, "n_estimators": n_est, "threshold": thr, "seed": SEED},
          open(RES / "adaboost_params.json", "w"), indent=2)
print(f"\nSaved figures to {FIG}/ and results to {RES}/")