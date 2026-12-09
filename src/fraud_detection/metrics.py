import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
)

from fraud_detection import config

THRESHOLDS = np.unique(np.r_[np.geomspace(1e-4, 0.01, 20), np.linspace(0.01, 0.99, 99)])


def evaluate(y_true, proba, amount, threshold=0.5) -> dict:
    _, fp, fn, _ = confusion_matrix(y_true, proba >= threshold, labels=[0, 1]).ravel()
    pred = (proba >= threshold).astype(int)
    return {
        "PR-AUC": float(average_precision_score(y_true, proba)),
        # it measures how well the model ranks the positive samples higher
        # than the negative samples
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        # precision = TP / (TP + FP),
        # it measures how many of the predicted frauds are actually frauds
        "recall": float(recall_score(y_true, pred)),
        # recall = TP / (TP + FN),
        # it measures how many of the actual frauds are detected
        "fp": int(fp),  # false positives
        "fn": int(fn),  # false negatives
        "cost": float(business_cost(y_true, proba, amount, threshold, cost_fp=config.COST_FP)),
        # cost = real money from missed frauds + manual review for false positives
    }


def business_cost(y, p, amount, t, cost_fp=config.COST_FP):
    pred = p >= t
    fn_cost = amount[(y == 1) & ~pred].sum()  # real money from missed frauds
    fp_cost = ((y == 0) & pred).sum() * cost_fp  # manual review for false positives
    return fn_cost + fp_cost


def pick_threshold(y, p, amount, cost_fp=config.COST_FP):
    grid = np.unique(np.r_[THRESHOLDS, np.quantile(p, np.linspace(0, 1, 2001))])
    costs = [business_cost(y, p, amount, t, cost_fp) for t in grid]
    return grid[np.argmin(costs)]
