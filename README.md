# Predicting Credit Card Default with Boosted Ensembles

CSCI 1420 Capstone, Fall 2026 — Luke Zhao

Predicts next-month credit card default on the UCI *Default of Credit Card Clients* dataset (30,000 clients, 23 features, ~22% default). A regularized logistic regression baseline is compared against tuned AdaBoost with engineered features and an out-of-fold decision threshold. See `report.pdf` for the full write-up.

## Results (test set, evaluated once)

| Model | ROC-AUC [95% CI] | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic regression (thr. 0.257) | 0.727 [0.711, 0.744] | 0.488 | 0.543 | 0.514 |
| AdaBoost, raw features (thr. 0.347) | 0.782 [0.766, 0.796] | 0.548 | 0.534 | 0.541 |
| AdaBoost, final (thr. 0.544) | 0.787 [0.772, 0.801] | 0.522 | 0.581 | 0.550 |

AdaBoost beats logistic regression by +0.060 ROC-AUC. The final model's gain over raw-feature AdaBoost (+0.005) is within noise.

## Structure

```
data/credit_default.csv   # UCI dataset (download separately)
eda.ipynb                 # exploratory analysis
logisticreg.py            # logistic regression baseline
adaboost.py               # stump baseline and first grid
adaboost_improve.py       # feature engineering, final model, one-time test eval
figures/                  # plots
results/                  # metrics, parameters, fitted models
```

## Setup and usage

```bash
pip install numpy pandas scikit-learn matplotlib jupyter
```

Download the dataset from UCI to `data/credit_default.csv` (rename `PAY_0` to `PAY_1` if the scripts don't). Then run from the repo root, in order:

```bash
jupyter notebook eda.ipynb
python logisticreg.py
python adaboost.py
python adaboost_improve.py
```

All scripts use the same stratified 60/20/20 split (seed 42). The test set is used only once, in `adaboost_improve.py`.

## Attribution

Data: Yeh and Lien, *Expert Systems with Applications*, 36(2):2473–2480, 2009. Models and metrics come from scikit-learn; preprocessing, feature engineering, search and selection rules, threshold selection, bootstrap and subgroup analysis, and plots are original work.

## Limitations

One split of one dataset from a single issuer and year. Demographic features add almost no accuracy and show subgroup gaps in false-positive rate, so this model should not be used for real lending decisions.