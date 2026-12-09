# fraud_utils.py
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np


COST_FP = 5.0


THRESHOLDS = np.unique(np.r_[np.geomspace(1e-4, 0.01, 20), np.linspace(0.01, 0.99, 99)])


def make_logreg():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def evaluate(name, y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {
            "model": name,
            "PR-AUC": average_precision_score(y_true, proba),  
            # it measures how well the model ranks the positive samples higher 
            # than the negative samples
            "precision": precision_score(y_true, pred, zero_division=0),  
            # precision = TP / (TP + FP), 
            # it measures how many of the predicted frauds are actually frauds
            "recall": recall_score(y_true, pred),  
            # recall = TP / (TP + FN), 
            # it measures how many of the actual frauds are detected
            "accuracy": accuracy_score(y_true, pred),  
            # accuracy = (TP + TN) / (TP + TN + FP + FN), 
            # accuracy = (TP + TN) / (TP + TN + FP + FN), 
            # it measures how many of the total predictions are correct
        }


def total_cost(y, p, amount, t, cost_fp=COST_FP):
    pred = p >= t
    fn_cost = amount[(y == 1) & ~pred].sum()     # real money from missed frauds
    fp_cost = ((y == 0) & pred).sum() * cost_fp  # manual review for false positives
    return fn_cost + fp_cost


def best_threshold(y, p, amount, cost_fp=COST_FP):
    grid = np.unique(np.r_[THRESHOLDS, np.quantile(p, np.linspace(0, 1, 2001))])
    costs = [total_cost(y, p, amount, t, cost_fp) for t in grid]
    return grid[np.argmin(costs)]
