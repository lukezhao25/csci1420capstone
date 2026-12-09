"""
Improving AdaBoost on UCI Default of Credit Card Clients (logistic regression untouched),
followed by a one-time final evaluation on the held-out test set.

Run from the project folder (needs data/credit_default.csv):
    python adaboost_improve.py

Same stratified 60/20/20 split (seed 42) as the other scripts. Everything is selected with
5-fold CV on the TRAINING set (same folds throughout, so comparisons are paired); validation
is only used to report and to choose the logistic-regression threshold. The TEST set is not
used in steps A-D. It is touched exactly once, in step E, after every choice has been made.
Set RUN_FINAL_TEST = False to skip step E.

Steps
  A. Feature engineering: compare feature sets at a fixed config (depth 3, lr 0.1, 400 rounds,
     the model chosen by adaboost.py) with paired CV ROC-AUC.
  B. Re-tune depth / learning rate / number of rounds on the chosen feature set, with a wider
     grid than before (the earlier best configs sat at the 400-round edge).
  C. Operating point: threshold tuned on out-of-fold training predictions, and balanced
     sample weights, compared by out-of-fold F1. Validation figures + model saved here.
  D. Calibration diagnostic (sigmoid) -- AdaBoost scores are not calibrated probabilities.
     Wrapped in try/except so a failure here cannot stop step E.
  E. Final test evaluation (logistic regression, previous AdaBoost, improved AdaBoost):
     metrics on train/val/test, bootstrap CIs for test ROC-AUC, paired bootstrap differences,
     test ROC/PR curves, test confusion matrix, train/val/test AUC bars, subgroup analysis.

Outputs: figures/adaboost_improve_*.png, figures/final_*.png,
         results/adaboost_improve_*.csv, results/final_*.csv, results/adaboost_improved.joblib
Runtime: roughly 5-20 minutes on 18,000 rows (QUICK = True for a fast smoke test).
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
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import AdaBoostClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, log_loss, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
QUICK = False
RUN_FINAL_TEST = True          # step E touches the test set; it is run once, after all selection
N_BOOT = 200 if QUICK else 1000
DATA = Path("data/credit_default.csv")
FIG, RES = Path("figures"), Path("results")
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

MAX_N = 200 if QUICK else 800
CHECKPOINTS = sorted({1, 5, 10, *range(20, MAX_N + 1, 20)})
DEPTHS = [1, 2] if QUICK else [1, 2, 3, 4]
LRS = [0.1, 0.3] if QUICK else [0.05, 0.1, 0.3]
PREV = dict(depth=3, lr=0.1, n=100 if QUICK else 400)   # config chosen by adaboost.py

PAY = [f"PAY_{i}" for i in range(1, 7)]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
AMT = [f"PAY_AMT{i}" for i in range(1, 7)]
DEMO = ["SEX", "AGE", "MARRIAGE"]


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
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)
    return X_tr, X_val, X_te, y_tr, y_val, y_te


# ------------------------------------------------- feature engineering
def add_engineered(X):
    """Row-wise features (no statistics learned from data, so no leakage).
    Shallow trees are axis-aligned, so they cannot form ratios or aggregates themselves."""
    X = X.copy()
    lim = X["LIMIT_BAL"]
    X["utilization_1"] = (X["BILL_AMT1"] / lim).clip(-1, 2)
    X["avg_utilization"] = (X[BILL].mean(axis=1) / lim).clip(-1, 2)
    X["avg_bill"] = X[BILL].mean(axis=1)
    X["bill_trend"] = ((X["BILL_AMT1"] - X["BILL_AMT6"]) / lim).clip(-2, 2)
    # PAY_AMT_k is paid in response to BILL_AMT_(k+1) (see the diagonal in the correlation matrix)
    owed = X[BILL[1:]].clip(lower=0).sum(axis=1)
    X["total_pay_ratio"] = (X[AMT[:-1]].sum(axis=1) / owed.where(owed > 0)).clip(0, 2).fillna(1.0)
    X["pay_ratio_1"] = (X["PAY_AMT1"] / X["BILL_AMT2"].where(X["BILL_AMT2"] > 0)).clip(0, 1).fillna(1.0)
    X["avg_pay_amt"] = X[AMT].mean(axis=1)
    X["n_zero_payments"] = (X[AMT] == 0).sum(axis=1)
    X["months_delinquent"] = (X[PAY] > 0).sum(axis=1)
    X["max_delay"] = X[PAY].max(axis=1)
    X["mean_pay_status"] = X[PAY].mean(axis=1)
    X["n_revolving"] = (X[PAY] == 0).sum(axis=1)
    X["delay_trend"] = X["PAY_1"] - X[PAY[1:]].mean(axis=1)
    return X


FEATURE_SETS = {
    "raw": lambda X: X,
    "raw, no demographics": lambda X: X.drop(columns=DEMO),
    "engineered": add_engineered,
    "engineered, no demographics": lambda X: add_engineered(X).drop(columns=DEMO),
    "engineered, compact": lambda X: add_engineered(X).drop(columns=BILL[1:] + AMT[1:]),
}


# --------------------------------------------------------------- helpers
def make_model(depth, n, lr):
    # NOTE: scikit-learn >= 1.2 uses `estimator=` (older versions: `base_estimator=`).
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=depth, random_state=SEED),
                              n_estimators=n, learning_rate=lr, random_state=SEED)


def metrics(y, p, thr, name):
    pred = (p >= thr).astype(int)
    return {"model": name, "threshold": round(float(thr), 4), "accuracy": accuracy_score(y, pred),
            "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred)}


def best_f1(y_true, proba):
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    j = int(np.argmax(f1[:-1]))
    return float(thr[j]), float(f1[j])


def fixed_cv_auc(Xd, y, depth, lr, n, tr, va):
    m = make_model(depth, n, lr).fit(Xd.iloc[tr], y.iloc[tr])
    return roc_auc_score(y.iloc[va], m.predict_proba(Xd.iloc[va])[:, 1])


def staged_cv_auc(Xd, y, depth, lr, tr, va):
    m = make_model(depth, MAX_N, lr).fit(Xd.iloc[tr], y.iloc[tr])
    yv, want, out = y.iloc[va], set(CHECKPOINTS), {}
    for i, p in enumerate(m.staged_predict_proba(Xd.iloc[va]), start=1):
        if i in want:
            out[i] = roc_auc_score(yv, p[:, 1])
    return [out[c] for c in CHECKPOINTS]


def oof_proba(Xd, y, depth, lr, n, weighted, folds):
    def one(tr, va):
        w = compute_sample_weight("balanced", y.iloc[tr]) if weighted else None
        m = make_model(depth, n, lr).fit(Xd.iloc[tr], y.iloc[tr], sample_weight=w)
        return va, m.predict_proba(Xd.iloc[va])[:, 1]
    out = np.zeros(len(y))
    for va, p in Parallel(n_jobs=-1)(delayed(one)(tr, va) for tr, va in folds):
        out[va] = p
    return out


X_tr, X_val, X_te, y_tr, y_val, y_te = load_and_split()
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
folds = list(cv.split(X_tr, y_tr))
print("=" * 70, "\nSPLITS\n" + "=" * 70)
for n, yy in [("train", y_tr), ("val", y_val), ("test (held out)", y_te)]:
    print(f"{n:16s} n={len(yy):6d}  default rate={yy.mean():.3f}")

# ============================================ A. feature-set comparison
print("\n" + "=" * 70, f"\nA. FEATURE SETS (depth {PREV['depth']}, lr {PREV['lr']}, {PREV['n']} rounds; 5-fold CV ROC-AUC)\n" + "=" * 70)
FS_tr = {k: fn(X_tr) for k, fn in FEATURE_SETS.items()}
jobs = [(k, f) for k in FS_tr for f in range(5)]
scores = Parallel(n_jobs=-1)(
    delayed(fixed_cv_auc)(FS_tr[k], y_tr, PREV["depth"], PREV["lr"], PREV["n"], *folds[f]) for k, f in jobs)
fold_auc = {k: np.array(scores[i * 5:(i + 1) * 5]) for i, k in enumerate(FS_tr)}
base = fold_auc["raw"]
fs_rows = [{"feature_set": k, "n_features": FS_tr[k].shape[1], "cv_auc": v.mean(), "cv_std": v.std(),
            "delta_vs_raw": (v - base).mean(), "delta_std": (v - base).std()} for k, v in fold_auc.items()]
fs = pd.DataFrame(fs_rows)
fs.to_csv(RES / "adaboost_improve_features.csv", index=False)
print(fs.round(4).to_string(index=False))
print("\ndelta_vs_raw is the mean PAIRED fold difference in ROC-AUC; compare it with delta_std.")

best_auc = fs["cv_auc"].max()
sel = fs[fs["cv_auc"] >= best_auc - 1e-3].sort_values(["n_features", "feature_set"]).iloc[0]
FS_NAME = sel["feature_set"]
print(f"\nChosen feature set: '{FS_NAME}' ({int(sel['n_features'])} features; CV AUC {sel['cv_auc']:.4f}, best {best_auc:.4f}). "
      f"Rule: fewest features within 0.001 AUC of the best.")
X_sel_tr = FS_tr[FS_NAME]
X_sel_val = FEATURE_SETS[FS_NAME](X_val)

plt.figure(figsize=(8, 4))
o = fs.sort_values("cv_auc")
plt.barh(o["feature_set"], o["cv_auc"], xerr=o["cv_std"], capsize=3, color="#4C72B0")
plt.xlim(o["cv_auc"].min() - 0.01, o["cv_auc"].max() + 0.01)
plt.xlabel("CV ROC-AUC (mean ± std)"); plt.title("AdaBoost: feature sets")
save("adaboost_improve_features")

# ===================================================== B. wider grid
print("\n" + "=" * 70, f"\nB. GRID on '{FS_NAME}' (5-fold CV, up to {MAX_N} rounds)\n" + "=" * 70)
configs = [(d, l) for d in DEPTHS for l in LRS]
out = Parallel(n_jobs=-1)(delayed(staged_cv_auc)(X_sel_tr, y_tr, d, l, *folds[f])
                          for d, l in configs for f in range(5))
rows, curves = [], {}
for ci, (d, l) in enumerate(configs):
    arr = np.array(out[ci * 5:(ci + 1) * 5])
    mean = arr.mean(0); curves[(d, l)] = mean
    j = int(np.argmax(mean))
    rows.append({"depth": d, "lr": l, "best_n": CHECKPOINTS[j], "cv_auc": mean[j], "cv_std": arr.std(0)[j]})
grid = pd.DataFrame(rows).sort_values("cv_auc", ascending=False)
grid.to_csv(RES / "adaboost_improve_grid.csv", index=False)
print(grid.round(4).to_string(index=False))
top = grid["cv_auc"].max()
b = grid[grid["cv_auc"] >= top - 1e-3].sort_values(["depth", "best_n", "lr"]).iloc[0]
depth, lr, n_est = int(b["depth"]), float(b["lr"]), int(b["best_n"])
print(f"\nChosen: depth={depth}, lr={lr}, n_estimators={n_est} (CV AUC {b['cv_auc']:.4f}; best {top:.4f}). "
      f"Rule: simplest config within 0.001 AUC of the best.")
edge = (grid["best_n"] >= MAX_N - 20).sum()
print(f"{edge} of {len(grid)} configs peaked within 20 rounds of the {MAX_N}-round limit.")

fig, ax = plt.subplots(figsize=(8, 5))
cols = dict(zip(DEPTHS, sns.color_palette("deep", len(DEPTHS))))
sty = dict(zip(LRS, ["-", "--", ":"][:len(LRS)]))
for (d, l), m in curves.items():
    ax.plot(CHECKPOINTS, m, color=cols[d], ls=sty[l], label=f"depth {d}, lr {l}")
ax.set(xlabel="number of estimators", ylabel="CV ROC-AUC", title=f"AdaBoost CV ROC-AUC ('{FS_NAME}')")
ax.legend(fontsize=7, ncol=2); save("adaboost_improve_grid")

# ============================ C. operating point: threshold / class weights
print("\n" + "=" * 70, "\nC. OPERATING POINT (out-of-fold training predictions)\n" + "=" * 70)
oof_plain = oof_proba(X_sel_tr, y_tr, depth, lr, n_est, False, folds)
oof_bal = oof_proba(X_sel_tr, y_tr, depth, lr, n_est, True, folds)
thr_plain, f1_plain = best_f1(y_tr, oof_plain)
thr_bal, f1_bal = best_f1(y_tr, oof_bal)
print(f"unweighted     : best OOF F1 {f1_plain:.4f} at threshold {thr_plain:.3f}  (OOF AUC {roc_auc_score(y_tr, oof_plain):.4f})")
print(f"balanced weight: best OOF F1 {f1_bal:.4f} at threshold {thr_bal:.3f}  (OOF AUC {roc_auc_score(y_tr, oof_bal):.4f})")
use_w = f1_bal > f1_plain + 0.002
print("Chosen:", "balanced weights + tuned threshold" if use_w else "unweighted + tuned threshold")

model = make_model(depth, n_est, lr).fit(X_sel_tr, y_tr)
model_bal = make_model(depth, n_est, lr).fit(X_sel_tr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr))
prev_model = make_model(PREV["depth"], PREV["n"], PREV["lr"]).fit(X_tr, y_tr)
prev_oof = oof_proba(X_tr, y_tr, PREV["depth"], PREV["lr"], PREV["n"], False, folds)
prev_thr, _ = best_f1(y_tr, prev_oof)

p_prev = prev_model.predict_proba(X_val)[:, 1]
p_new = model.predict_proba(X_sel_val)[:, 1]
p_bal = model_bal.predict_proba(X_sel_val)[:, 1]
res = pd.DataFrame([
    metrics(y_tr, prev_model.predict_proba(X_tr)[:, 1], 0.5, "previous AdaBoost @0.5 (train)"),
    metrics(y_val, p_prev, 0.5, "previous AdaBoost @0.5 (val)"),
    metrics(y_val, p_prev, prev_thr, "previous AdaBoost + tuned thr (val)"),
    metrics(y_tr, model.predict_proba(X_sel_tr)[:, 1], 0.5, "improved @0.5 (train)"),
    metrics(y_val, p_new, 0.5, "improved @0.5 (val)"),
    metrics(y_val, p_new, thr_plain, "improved + tuned thr (val)"),
    metrics(y_val, p_bal, 0.5, "improved + balanced weights @0.5 (val)"),
    metrics(y_val, p_bal, thr_bal, "improved + balanced weights + tuned thr (val)"),
])
res.to_csv(RES / "adaboost_improve_results.csv", index=False)
print("\n" + "=" * 70, "\nRESULTS (train / validation)\n" + "=" * 70)
print(res.round(3).to_string(index=False))

p_final, thr_final, final_model = (p_bal, thr_bal, model_bal) if use_w else (p_new, thr_plain, model)

# ----------------------------------------------------------- figures
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
curves_pr = [("Previous AdaBoost", p_prev), ("Improved AdaBoost", p_final)]
lr_path = RES / "logreg_model.joblib"
if lr_path.exists():
    curves_pr.insert(0, ("Logistic regression", joblib.load(lr_path)["model"].predict_proba(X_val)[:, 1]))
for lab, p in curves_pr:
    fpr, tpr, _ = roc_curve(y_val, p); ax[0].plot(fpr, tpr, label=f"{lab} (AUC={roc_auc_score(y_val, p):.3f})")
    pr, rc, _ = precision_recall_curve(y_val, p); ax[1].plot(rc, pr, label=f"{lab} (AP={average_precision_score(y_val, p):.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=1)
ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (validation)")
ax[1].axhline(y_val.mean(), color="k", ls="--", lw=1)
ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall (validation)")
ax[0].legend(); ax[1].legend(); save("adaboost_improve_roc_pr")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, t, title in [(ax[0], 0.5, "threshold = 0.5"), (ax[1], thr_final, f"threshold = {thr_final:.2f} (tuned)")]:
    sns.heatmap(confusion_matrix(y_val, p_final >= t), annot=True, fmt="d", cmap="Blues", cbar=False, ax=a,
                xticklabels=["no default", "default"], yticklabels=["no default", "default"])
    a.set(xlabel="predicted", ylabel="actual", title=f"Improved AdaBoost, {title}")
save("adaboost_improve_confusion")

ts = np.linspace(0.05, 0.95, 91)
sweep = pd.DataFrame({"precision": [precision_score(y_val, p_final >= t, zero_division=0) for t in ts],
                      "recall": [recall_score(y_val, p_final >= t) for t in ts],
                      "f1": [f1_score(y_val, p_final >= t) for t in ts]}, index=ts)
ax = sweep.plot(figsize=(6, 4)); ax.axvline(thr_final, color="gray", ls="--", label="chosen threshold")
ax.set(xlabel="decision threshold", ylabel="score", title="Improved AdaBoost: metrics vs threshold (val)"); ax.legend()
save("adaboost_improve_threshold_sweep")

# train vs validation across boosting rounds (chosen config, final weighting)
long = make_model(depth, MAX_N, lr)
long.fit(X_sel_tr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr) if use_w else None)
tr_auc, va_auc, tr_err, va_err = [], [], [], []
for a_, b_ in zip(long.staged_predict_proba(X_sel_tr), long.staged_predict_proba(X_sel_val)):
    tr_auc.append(roc_auc_score(y_tr, a_[:, 1])); va_auc.append(roc_auc_score(y_val, b_[:, 1]))
    tr_err.append(np.mean((a_[:, 1] >= thr_final) != y_tr)); va_err.append(np.mean((b_[:, 1] >= thr_final) != y_val))
st = range(1, MAX_N + 1)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(st, tr_auc, label="train"); ax[0].plot(st, va_auc, label="validation")
ax[0].axvline(n_est, color="gray", ls="--", lw=1, label=f"chosen n={n_est}")
ax[0].set(xlabel="number of estimators", ylabel="ROC-AUC", title="ROC-AUC vs boosting rounds")
ax[1].plot(st, tr_err, label="train"); ax[1].plot(st, va_err, label="validation")
ax[1].set(xlabel="number of estimators", ylabel=f"error at threshold {thr_final:.2f}", title="Error vs boosting rounds")
ax[0].legend(); ax[1].legend(); save("adaboost_improve_error_vs_estimators")

perm = permutation_importance(final_model, X_sel_val, y_val, scoring="roc_auc", n_repeats=5,
                              random_state=SEED, n_jobs=-1)
pimp = pd.Series(perm.importances_mean, index=X_sel_tr.columns)
pstd = pd.Series(perm.importances_std, index=X_sel_tr.columns)
top15 = pimp.sort_values().tail(15)
plt.figure(figsize=(7, 5.5))
top15.plot(kind="barh", xerr=pstd[top15.index], color=["#C44E52" if c not in X_val.columns else "#4C72B0" for c in top15.index])
plt.xlabel("drop in validation ROC-AUC when shuffled"); plt.title("Permutation importance (red = engineered)")
save("adaboost_improve_importance")
print("\n" + "=" * 70, "\nTOP FEATURES (permutation importance, validation)\n" + "=" * 70)
print(pimp.sort_values(ascending=False).head(12).round(4).to_string())

# --------------------------------------------------------------- save (before D and E)
joblib.dump({"model": final_model, "feature_set": FS_NAME, "features": list(X_sel_tr.columns),
             "threshold": thr_final, "balanced_weights": bool(use_w), "depth": depth, "lr": lr,
             "n_estimators": n_est}, RES / "adaboost_improved.joblib")
json.dump({"feature_set": FS_NAME, "depth": depth, "learning_rate": lr, "n_estimators": n_est,
           "balanced_weights": bool(use_w), "threshold": thr_final, "seed": SEED},
          open(RES / "adaboost_improve_params.json", "w"), indent=2)
print(f"\nSaved model and parameters to {RES}/")

# ================================================== D. calibration (diagnostic only)
try:
    cal = CalibratedClassifierCV(estimator=make_model(depth, n_est, lr), method="sigmoid", cv=5)
    cal.fit(X_sel_tr, y_tr)
    p_cal = cal.predict_proba(X_sel_val)[:, 1]
    print("\n" + "=" * 70, "\nD. CALIBRATION (unweighted improved model, validation)\n" + "=" * 70)
    print(pd.DataFrame({"brier": [brier_score_loss(y_val, p_new), brier_score_loss(y_val, p_cal)],
                        "log_loss": [log_loss(y_val, p_new), log_loss(y_val, p_cal)],
                        "roc_auc": [roc_auc_score(y_val, p_new), roc_auc_score(y_val, p_cal)]},
                       index=["raw AdaBoost scores", "sigmoid-calibrated"]).round(4).to_string())
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    for lab, p in [("raw AdaBoost", p_new), ("sigmoid-calibrated", p_cal)]:
        f_, m_ = calibration_curve(y_val, p, n_bins=10, strategy="quantile"); ax.plot(m_, f_, marker="o", label=lab)
    ax.plot([0, 1], [0, 1], "k--", label="perfect"); ax.set(xlabel="mean predicted probability", ylabel="observed default rate", title="Calibration (validation)")
    ax.legend(); save("adaboost_improve_calibration")
except Exception as e:                      # diagnostic only: never block the final evaluation
    plt.close("all")
    print(f"\n[D. calibration skipped: {type(e).__name__}: {e}]")

# ===================================================== E. FINAL TEST EVALUATION
if RUN_FINAL_TEST:
    print("\n" + "=" * 70, "\nE. FINAL TEST EVALUATION (test set used once, no further changes)\n" + "=" * 70)
    X_sel_te = FEATURE_SETS[FS_NAME](X_te)

    # name -> (train scores, val scores, test scores, tuned threshold)
    models = {}
    if lr_path.exists():
        lr_model = joblib.load(lr_path)["model"]
        pv = lr_model.predict_proba(X_val)[:, 1]
        lr_thr, _ = best_f1(y_val, pv)      # LR threshold chosen on validation F1 (as in the report)
        models["Logistic regression"] = (lr_model.predict_proba(X_tr)[:, 1], pv,
                                         lr_model.predict_proba(X_te)[:, 1], lr_thr)
    else:
        print("[logreg_model.joblib not found: logistic regression omitted from step E]")
    models["AdaBoost (previous, tuned)"] = (prev_model.predict_proba(X_tr)[:, 1], p_prev,
                                            prev_model.predict_proba(X_te)[:, 1], prev_thr)
    models["AdaBoost (improved, final)"] = (final_model.predict_proba(X_sel_tr)[:, 1], p_final,
                                            final_model.predict_proba(X_sel_te)[:, 1], thr_final)

    rows = []
    for split, yy in [("train", y_tr), ("val", y_val), ("test", y_te)]:
        r = metrics(yy, np.zeros(len(yy)), 0.5, "Majority class"); r.update(split=split, operating_point="thr 0.5"); rows.append(r)
    for name, (pt, pv_, pe, thr) in models.items():
        for split, yy, p in [("train", y_tr, pt), ("val", y_val, pv_), ("test", y_te, pe)]:
            for lab, t in [("thr 0.5", 0.5), ("tuned thr", thr)]:
                r = metrics(yy, p, t, name); r.update(split=split, operating_point=lab); rows.append(r)
    final_df = pd.DataFrame(rows)
    final_df.to_csv(RES / "final_results_all_splits.csv", index=False)
    print("\nTEST metrics:")
    print(final_df[final_df.split == "test"].drop(columns="split").round(3).to_string(index=False))
    print("\nROC-AUC by split (train / val / test):")
    print(final_df[final_df.operating_point == "thr 0.5"].pivot(index="model", columns="split", values="roc_auc")
          [["train", "val", "test"]].round(4).to_string())

    # --- bootstrap CIs for test ROC-AUC and paired differences (resample test clients)
    rng = np.random.default_rng(SEED)
    yt = y_te.to_numpy(); n_te = len(yt)
    pe_all = {k: v[2] for k, v in models.items()}
    boot = {k: np.empty(N_BOOT) for k in pe_all}
    for bi in range(N_BOOT):
        idx = rng.integers(0, n_te, n_te)
        if yt[idx].min() == yt[idx].max():
            idx = rng.integers(0, n_te, n_te)
        for k, p in pe_all.items():
            boot[k][bi] = roc_auc_score(yt[idx], p[idx])
    ci_rows = [{"model": k, "test_auc": roc_auc_score(yt, pe_all[k]),
                "ci_low": np.percentile(v, 2.5), "ci_high": np.percentile(v, 97.5)} for k, v in boot.items()]
    names = list(pe_all)
    for a_n, b_n in [(names[-1], names[-2])] + ([(names[-1], names[0])] if len(names) > 2 else []):
        d = boot[a_n] - boot[b_n]
        ci_rows.append({"model": f"DIFF {a_n} - {b_n}", "test_auc": roc_auc_score(yt, pe_all[a_n]) - roc_auc_score(yt, pe_all[b_n]),
                        "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5)})
    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(RES / "final_test_auc_ci.csv", index=False)
    print(f"\nTest ROC-AUC with 95% bootstrap CI ({N_BOOT} resamples):")
    print(ci_df.round(4).to_string(index=False))

    # --- test ROC / PR curves with the tuned operating points marked
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, (_, _, pe, thr) in models.items():
        fpr, tpr, _ = roc_curve(y_te, pe)
        ln, = ax[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_te, pe):.3f})")
        pr, rc, _ = precision_recall_curve(y_te, pe)
        ax[1].plot(rc, pr, color=ln.get_color(), label=f"{name} (AP={average_precision_score(y_te, pe):.3f})")
        pred = pe >= thr
        ax[0].scatter(((pred) & (yt == 0)).sum() / (yt == 0).sum(), ((pred) & (yt == 1)).sum() / (yt == 1).sum(),
                      color=ln.get_color(), edgecolor="k", zorder=5)
        ax[1].scatter(recall_score(y_te, pred), precision_score(y_te, pred, zero_division=0),
                      color=ln.get_color(), edgecolor="k", zorder=5)
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (test); dots = tuned thresholds")
    ax[1].axhline(y_te.mean(), color="k", ls="--", lw=1)
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall (test); dots = tuned thresholds")
    ax[0].legend(fontsize=8); ax[1].legend(fontsize=8); save("final_test_roc_pr")

    # --- test confusion matrix for the final model
    fig, ax = plt.subplots(figsize=(4.6, 4))
    sns.heatmap(confusion_matrix(y_te, models["AdaBoost (improved, final)"][2] >= thr_final),
                annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["no default", "default"], yticklabels=["no default", "default"])
    ax.set(xlabel="predicted", ylabel="actual", title=f"Final model, test set (threshold {thr_final:.2f})")
    save("final_test_confusion")

    # --- train / val / test ROC-AUC per model
    auc_tab = final_df[final_df.operating_point == "thr 0.5"].pivot(index="model", columns="split", values="roc_auc")[["train", "val", "test"]]
    auc_tab = auc_tab.drop(index="Majority class", errors="ignore")
    ax = auc_tab.plot(kind="bar", figsize=(7, 4), rot=15, color=["#4C72B0", "#55A868", "#C44E52"])
    ax.set(ylabel="ROC-AUC", title="ROC-AUC by split", ylim=(max(0.5, auc_tab.values.min() - 0.03), auc_tab.values.max() + 0.02))
    save("final_generalization")

    # --- subgroup check for the final model (sensitive attributes) at the tuned threshold
    pe_f = models["AdaBoost (improved, final)"][2]
    grp = pd.DataFrame({"SEX": X_te["SEX"].map({1: "male", 2: "female"}).to_numpy(),
                        "AGE band": pd.cut(X_te["AGE"], [0, 29, 39, 49, 120], labels=["<30", "30-39", "40-49", "50+"]).astype(str).to_numpy(),
                        "MARRIAGE": X_te["MARRIAGE"].map({1: "married", 2: "single", 3: "other"}).to_numpy(),
                        "y": yt, "pred": (pe_f >= thr_final).astype(int), "score": pe_f})
    g_rows = []
    for col in ["SEX", "AGE band", "MARRIAGE"]:
        for val, g in grp.groupby(col):
            pos, neg = g[g.y == 1], g[g.y == 0]
            g_rows.append({"attribute": col, "group": val, "n": len(g), "default_rate": g.y.mean(),
                           "flagged_rate": g.pred.mean(),
                           "recall (TPR)": pos.pred.mean() if len(pos) else np.nan,
                           "false_positive_rate": neg.pred.mean() if len(neg) else np.nan,
                           "precision": g[g.pred == 1].y.mean() if g.pred.sum() else np.nan,
                           "roc_auc": roc_auc_score(g.y, g.score) if g.y.nunique() == 2 else np.nan})
    grp_df = pd.DataFrame(g_rows)
    grp_df.to_csv(RES / "final_test_subgroups.csv", index=False)
    print("\nSubgroup metrics, final model, test set (small groups are noisy):")
    print(grp_df.round(3).to_string(index=False))

    json.dump({"final_model": "AdaBoost (improved)", "feature_set": FS_NAME, "n_features": int(X_sel_tr.shape[1]),
               "depth": depth, "learning_rate": lr, "n_estimators": n_est, "balanced_weights": bool(use_w),
               "threshold": thr_final, "test_n": int(n_te), "test_defaulters": int(yt.sum()), "seed": SEED},
              open(RES / "final_summary.json", "w"), indent=2)
    print(f"\nSaved final figures (figures/final_*.png) and tables (results/final_*.csv)")