"""Evaluation metrics. AUC uses p_ai; balanced accuracy and macro-F1 use labels at the fixed 0.5 threshold."""
import numpy as np
from sklearn import metrics as skm

THRESHOLD = 0.5


def predict_labels(p_ai) -> np.ndarray:
    return (np.asarray(p_ai) >= THRESHOLD).astype(int)


def auc(y_true, p_ai) -> float:
    return float(skm.roc_auc_score(y_true, p_ai))


def balanced_accuracy(y_true, y_pred) -> float:
    return float(skm.balanced_accuracy_score(y_true, y_pred))


def macro_f1(y_true, y_pred) -> float:
    return float(skm.f1_score(y_true, y_pred, average="macro"))


def confusion_matrix(y_true, y_pred) -> dict:
    tn, fp, fn, tp = skm.confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def binary_metrics(y_true, p_ai) -> dict:
    y_pred = predict_labels(p_ai)
    return {
        "auc": auc(y_true, p_ai),
        "balanced_accuracy": balanced_accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred),
    }


def accuracy_by_group(y_true, y_pred, groups) -> dict:
    """Share of correct binary predictions within each group, e.g. each 3-class label."""
    correct = np.asarray(y_true) == np.asarray(y_pred)
    groups = np.asarray(groups)
    return {str(g): float(correct[groups == g].mean()) for g in sorted(set(groups))}
