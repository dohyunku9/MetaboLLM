"""
Classification metrics shared across all methods (GIN proposed model, comparison
baselines) and the evaluation stage, so every method is scored identically.
"""

import numpy as np
from sklearn.metrics import roc_curve, confusion_matrix


def accuracies(y_true, y_pred, adaptive=True):
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    if adaptive:
        fpr, tpr, thresholds = roc_curve(y_true, y_pred, pos_label=1)
        dist = fpr ** 2 + (1 - tpr) ** 2
        best_thres = thresholds[np.argmin(dist)]
    else:
        best_thres = 0.5

    y_pred_val = np.where(np.array(y_pred).flatten() >= best_thres, 1, 0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_val).ravel()
    accuracy = (tp + tn) / (tn + fp + fn + tp)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        'accuracy': accuracy,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'threshold': best_thres
    }
