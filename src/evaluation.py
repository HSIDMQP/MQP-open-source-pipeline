
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from .config import categories


# =====================================================
# 1. MODEL EVALUATION
# =====================================================
# This file contains the evaluation functions used to
# measure the classification performance of each model.
#
# Evaluation is performed by comparing the model predictions
# against the original Topic_group ground-truth labels.
# =====================================================


def calculate_metrics(y_true, y_pred):
    """
    Calculate the main classification performance metrics.

    Args:
        y_true (Series): Actual document categories.
        y_pred (Series): Categories predicted by the model.

    Returns:
        tuple: Metrics dictionary and filtered evaluation labels,
               or None if no valid ground-truth labels exist.
    """

    # Convert labels to strings and remove surrounding whitespace.
    y_true = y_true.astype(str).str.strip()
    y_pred = y_pred.astype(str).str.strip()

    # Only retain documents whose actual labels match
    # one of the predefined classification categories.
    valid_rows = y_true.isin(categories)

    evaluation_true = y_true[valid_rows]
    evaluation_pred = y_pred[valid_rows]

    # Stop evaluation if the dataset contains no valid labels.
    if len(evaluation_true) == 0:
        return None

    # -------------------------------------------------
    # 2. CALCULATE PERFORMANCE METRICS
    # -------------------------------------------------

    # Calculate accuracy, macro precision, macro recall,
    # and macro F1-score.
    #
    # Macro averaging gives equal importance to every category,
    # regardless of the number of documents in each category.
    metrics = {

        "Accuracy": accuracy_score(
            evaluation_true,
            evaluation_pred
        ),

        "Precision": precision_score(
            evaluation_true,
            evaluation_pred,
            labels=categories,
            average="macro",
            zero_division=0
        ),

        "Recall": recall_score(
            evaluation_true,
            evaluation_pred,
            labels=categories,
            average="macro",
            zero_division=0
        ),

        "F1 Score": f1_score(
            evaluation_true,
            evaluation_pred,
            labels=categories,
            average="macro",
            zero_division=0
        ),

        "Valid Documents": len(evaluation_true),

        # Count predictions that returned either Invalid or Error.
        "Invalid Predictions": sum(
            p in ["Invalid", "Error"]
            for p in evaluation_pred
        )
    }

    # Return the metrics together with the filtered labels.
    # These labels are reused when generating the classification
    # report and confusion matrix.
    return metrics, evaluation_true, evaluation_pred


# =====================================================
# 3. GENERATE CLASSIFICATION REPORT
# =====================================================

def generate_classification_report(evaluation_true, evaluation_pred):
    """
    Generate a detailed classification report for every category.

    The report includes precision, recall, F1-score, and support.
    """

    report = classification_report(
        evaluation_true,
        evaluation_pred,
        labels=categories,
        zero_division=0,
        output_dict=True
    )

    # Convert the report dictionary into a DataFrame
    # so it can be saved as a CSV file.
    report_df = pd.DataFrame(report).transpose()

    return report_df


# =====================================================
# 4. GENERATE CONFUSION MATRIX
# =====================================================

def generate_confusion_matrix(evaluation_true, evaluation_pred):
    """
    Generate a confusion matrix showing the relationship
    between actual and predicted classification categories.

    The category order follows the predefined categories list.
    """

    cm = confusion_matrix(
        evaluation_true,
        evaluation_pred,
        labels=categories
    )

    return cm
