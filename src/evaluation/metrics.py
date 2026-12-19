"""
Evaluation metrics for Cervical Cancer VIA Scoring.

Clinical Philosophy
-------------------
The model predicts clinical observations rather than the
final diagnosis. Therefore, evaluation is performed for
each clinical observation independently.

Metrics Included
----------------
- Accuracy
- Precision (Macro)
- Recall (Macro)
- F1 Score (Macro)
- Sensitivity (Macro)
- Specificity (Macro)
- Mean Absolute Error (Ordinal)
- Score Error Distribution
- Confusion Matrix
"""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ============================================================
# Basic Metrics
# ============================================================

# Accuracy
def compute_accuracy(y_true, y_pred):
    """Classification Accuracy"""
    return accuracy_score(y_true, y_pred)

# Precision
def compute_precision(y_true, y_pred):
    """Macro Precision"""
    return precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

# Recall
def compute_recall(y_true, y_pred):
    """Macro Recall"""
    return recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

# F1 Score
def compute_f1(y_true, y_pred):
    """Macro F1 Score"""
    return f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

# ============================================================
# Ordinal Metrics
# ============================================================

# MAE
def compute_mae_score(y_true, y_pred):
    """
    Mean Absolute Error for ordinal labels.

    Useful because VIA scores (0,1,2)
    are ordinal rather than categorical.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return float(np.mean(np.abs(y_true - y_pred)))

# Score Error Distribution
def compute_score_error_distribution(y_true, y_pred):
    """
    Returns percentage of predictions that are

    Exact
    Off by One
    Off by Two
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    error = np.abs(y_true - y_pred)

    return {
        "exact":
            float(np.mean(error == 0)),

        "off_by_one":
            float(np.mean(error == 1)),

        "off_by_two":
            float(np.mean(error == 2))
    }

# ============================================================
# Confusion Matrix
# ============================================================

def compute_confusion(y_true, y_pred):

    return confusion_matrix(
        y_true,
        y_pred,
        labels=[0,1,2]
    )

# ============================================================
# Medical Metrics
# ============================================================

# Sensitivity
def compute_sensitivity(cm):
    """
    Macro Sensitivity (Recall)

    One-vs-Rest implementation with clinical handling for undefined edge cases.
    """

    tp = np.diag(cm)
    fn = cm.sum(axis=1) - tp
    
    # Calculate the denominator for each class (Total Actual Positives)
    denominator = tp + fn

    # If denominator is 0 (no actual positive samples exist for this class),
    # set sensitivity to np.nan instead of 0. Otherwise, compute normally.
    sensitivity = np.where(denominator == 0, np.nan, tp / (denominator + 1e-8))

    # Use np.nanmean to average only the valid, defined classes
    return float(np.nanmean(sensitivity))
# Specificity
def compute_specificity(cm):
    """
    Macro Specificity

    One-vs-Rest implementation with clinical handling for undefined edge cases.
    """

    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = cm.sum() - (tp + fp + fn)
    
    # Calculate the denominator for each class
    denominator = tn + fp

    # If denominator is 0 (no true negatives or false positives exist), 
    # set specificity to np.nan instead of 0. Otherwise, compute normally.
    specificity = np.where(denominator == 0, np.nan, tn / (denominator + 1e-8))

    # Use np.nanmean to average only the valid, defined classes
    return float(np.nanmean(specificity))
# ============================================================
# Single Task Evaluation
# ============================================================

def compute_metrics(
    y_true,
    y_pred
):
    """
    Computes all evaluation metrics for one
    clinical observation.

    Returns
    -------
    metrics : dict
    cm : ndarray
    """

    cm = compute_confusion(
        y_true,
        y_pred
    )

    metrics = {
        "accuracy":
            compute_accuracy(
                y_true,
                y_pred
            ),

        "precision":
            compute_precision(
                y_true,
                y_pred
            ),

        "recall":
            compute_recall(
                y_true,
                y_pred
            ),

        "f1":
            compute_f1(
                y_true,
                y_pred
            ),

        "mae": 
            compute_mae_score(
                y_true,
                y_pred
            ),

        "sensitivity":
            compute_sensitivity(cm),

        "specificity":
            compute_specificity(cm),

        "score_error":
            compute_score_error_distribution(
                y_true,
                y_pred
            )
    }

    return metrics, cm

# ============================================================
# Multi-task Evaluation
# ============================================================

def compute_all_metrics(predictions, targets):
    """
    Computes metrics for all clinical observations.

    Parameters
    ----------
    predictions : dict
    {
        task_name : ndarray
    }

    targets : dict
    {
        task_name : ndarray
    }

    Returns
    -------
    results : dict
    {
        task_name :
        {
            metrics...
        }
    }

    confusion_matrices : dict
    {
        task_name :
        confusion_matrix
    }
    """

    results = {}

    confusion_matrices = {}

    for task in predictions.keys():

        metrics, cm = compute_metrics(

            targets[task],

            predictions[task]

        )

        results[task] = metrics

        confusion_matrices[task] = cm

    return results, confusion_matrices