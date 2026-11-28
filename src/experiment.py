
import pandas as pd
import json

from tqdm import tqdm

from .config import (
    MODELS,
    RESULTS_FOLDER,
    categories
)

from .classifier import classify_document

from .results import (
    get_next_run_number,
    update_overall_comparison
)

from .evaluation import (
    calculate_metrics,
    generate_classification_report,
    generate_confusion_matrix
)


# =====================================================
# 1. PROCESS ONE DATASET
# =====================================================
# This file coordinates the complete experiment for a
# single dataset.
#
# It brings together the classification, evaluation,
# and result-saving functions from the other modules.
#
# Every configured model is evaluated independently
# using the same original dataset.
# =====================================================


def process_dataset(input_file):
    """
    Run the classification experiment for one dataset.

    Args:
        input_file (Path): Path to the selected CSV dataset.

    The function:
        1. Loads and validates the dataset.
        2. Creates a new experiment run folder.
        3. Classifies documents using each configured model.
        4. Calculates evaluation metrics.
        5. Saves predictions, reports, and confusion matrices.
    """

    print("\n" + "=" * 60)
    print(f"PROCESSING DATASET: {input_file}")
    print("=" * 60)

    # -------------------------------------------------
    # 2. LOAD DATASET
    # -------------------------------------------------

    # Read the selected CSV file into a DataFrame.
    df = pd.read_csv(input_file)

    # Verify that the dataset contains the required columns.
    required_columns = ["Document", "Topic_group"]

    for column in required_columns:

        if column not in df.columns:

            print(f"Missing required column: {column}")
            return

    # Extract the dataset name without its CSV extension.
    dataset_name = input_file.stem

    # -------------------------------------------------
    # 3. CREATE A NEW RUN FOLDER
    # -------------------------------------------------

    # Each dataset has its own results directory.
    dataset_folder = RESULTS_FOLDER / dataset_name

    # Find the next available run number to avoid
    # overwriting results from previous experiments.
    run_number = get_next_run_number(dataset_folder)

    run_folder = dataset_folder / f"run{run_number}"

    run_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    RUN_ID = f"run{run_number}"

    print(f"\nStarting experiment: {RUN_ID}")
    print(f"Results folder: {run_folder}")

    # -------------------------------------------------
    # 4. RUN MODELS
    # -------------------------------------------------

    # Iterate through the configured language models.
    # Each model independently classifies the documents
    # from the selected dataset.
    for model in MODELS:

        print("\n" + "=" * 60)
        print(f"RUNNING MODEL: {model}")
        print("=" * 60)

        # Create a model-specific folder name by replacing
        # characters that are unsuitable for folder names.
        model_name = (
            model.replace(":", "_")
            .replace(".", "_")
        )

        output_folder = run_folder / model_name

        output_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        # -------------------------------------------------
        # 5. DEFINE OUTPUT FILE PATHS
        # -------------------------------------------------

        # Each model receives its own directory containing
        # predictions and evaluation results.
        results_file = output_folder / "classification_results.csv"

        metrics_file = output_folder / "model_metrics.csv"

        report_file = output_folder / "classification_report.csv"

        confusion_file = output_folder / "confusion_matrices.json"

        # Use a fresh copy of the original dataset so that
        # predictions from different models remain separate.
        model_df = df.copy()

        # Define the column used to store model predictions.
        column_name = "Predicted_" + model_name

        predictions = []

        # -------------------------------------------------
        # 6. CLASSIFY DOCUMENTS
        # -------------------------------------------------

        # Process every document individually using the current model.
        for document in tqdm(
            model_df["Document"],
            desc=f"{model}",
            unit="document"
        ):

            # Empty or missing documents are recorded as Invalid.
            if pd.isna(document) or str(document).strip() == "":

                predictions.append("Invalid")
                continue

            # Send the document to Ollama and retrieve its prediction.
            prediction = classify_document(
                model,
                str(document)
            )

            predictions.append(prediction)

        # -------------------------------------------------
        # 7. SAVE CLASSIFICATION PREDICTIONS
        # -------------------------------------------------

        # Add the model predictions as a new column to the dataset.
        model_df[column_name] = predictions

        # Save the original dataset together with the predictions.
        model_df.to_csv(
            results_file,
            index=False
        )

        print(f"\nPredictions saved: {results_file}")

        # -------------------------------------------------
        # 8. CALCULATE EVALUATION METRICS
        # -------------------------------------------------

        # Compare the predicted categories against the actual
        # Topic_group labels from the original dataset.
        evaluation = calculate_metrics(
            model_df["Topic_group"],
            pd.Series(predictions)
        )

        # Skip further evaluation if no valid ground-truth labels exist.
        if evaluation is None:

            print("No valid ground-truth categories found.")
            continue

        metrics, evaluation_true, evaluation_pred = evaluation

        # Add experiment identification information to the metrics.
        metrics = {

            "Run_ID": RUN_ID,

            "Dataset": input_file.name,

            "Model": model,

            **metrics
        }

        # -------------------------------------------------
        # 9. SAVE MODEL METRICS
        # -------------------------------------------------

        # Save the individual model evaluation metrics.
        pd.DataFrame([metrics]).to_csv(
            metrics_file,
            index=False
        )

        # Append the model results to the overall comparison file.
        update_overall_comparison(metrics)

        # -------------------------------------------------
        # 10. GENERATE CLASSIFICATION REPORT
        # -------------------------------------------------

        # Generate category-level precision, recall, F1-score,
        # and support values.
        report_df = generate_classification_report(
            evaluation_true,
            evaluation_pred
        )

        # Save the classification report as a CSV file.
        report_df.to_csv(
            report_file
        )

        # -------------------------------------------------
        # 11. GENERATE CONFUSION MATRIX
        # -------------------------------------------------

        # Generate the confusion matrix using the predefined
        # classification category order.
        cm = generate_confusion_matrix(
            evaluation_true,
            evaluation_pred
        )

        # Combine the confusion matrix with experiment metadata.
        confusion_data = {

            "Run_ID": RUN_ID,

            "Dataset": input_file.name,

            "Model": model,

            "Categories": categories,

            "Matrix": cm.tolist()
        }

        # Save the confusion matrix and associated metadata as JSON.
        with open(confusion_file, "w") as f:

            json.dump(
                confusion_data,
                f,
                indent=4
            )

        print(f"\nConfusion matrix saved: {confusion_file}")

        # -------------------------------------------------
        # 12. DISPLAY MODEL EVALUATION
        # -------------------------------------------------

        # Display the calculated metrics in the terminal.
        print("\nModel evaluation:")

        print(
            pd.DataFrame([metrics]).to_string(
                index=False
            )
        )

    # -------------------------------------------------
    # 13. DATASET COMPLETION
    # -------------------------------------------------

    print("\n" + "=" * 60)
    print(f"COMPLETED DATASET: {dataset_name}")
    print(f"Completed run: {RUN_ID}")
    print("=" * 60)
