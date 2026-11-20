
import pandas as pd
import requests
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from pathlib import Path
from datetime import datetime
import json


# =====================================================
# 1. CONFIGURATION
# =====================================================

DATA_FOLDER = Path("data")
RESULTS_FOLDER = Path("results")

# Select the models you want to test.
# Use only one model for an initial test.
MODELS = [
    "qwen3:8b"
    # "llama3.1:8b",
    # "mistral:7b",
    # "gemma4:12b",
    # "phi4:latest"
]

OLLAMA_URL = "http://localhost:11434/api/generate"

# =====================================================
# 2. DATASET SELECTION
# =====================================================

def select_datasets():

    # Find all CSV files in the data folder
    available_datasets = sorted(DATA_FOLDER.glob("*.csv"))

    if not available_datasets:

        print("\nNo CSV datasets found in the data folder.")
        return []

    print("\n" + "=" * 60)
    print("AVAILABLE DATASETS")
    print("=" * 60)

    for i, dataset in enumerate(available_datasets, start=1):
        print(f"{i}. {dataset.name}")

    print("\n0. Select all datasets")

    while True:

        choice = input(
            "\nSelect dataset number(s), separated by commas: "
        ).strip()

        if choice == "0":
            return available_datasets

        try:

            selected_numbers = [
                int(number.strip())
                for number in choice.split(",")
            ]

            if (
                not selected_numbers
                or len(set(selected_numbers)) != len(selected_numbers)
                or any(
                    number < 1 or number > len(available_datasets)
                    for number in selected_numbers
                )
            ):

                print("Invalid selection. Please try again.")
                continue

            return [
                available_datasets[number - 1]
                for number in selected_numbers
            ]

        except ValueError:

            print("Please enter valid numbers.")

# =====================================================
# 3. ALLOWED CATEGORIES
# =====================================================

categories = [
    "Hardware",
    "HR Support",
    "Access",
    "Miscellaneous",
    "Storage",
    "Purchase",
    "Internal Project",
    "Administrative rights"
]


# =====================================================
# 4. CLASSIFICATION PROMPT
# =====================================================

prompt_template = """
You are a legal document analyst with expertise in technical categorization.

Classify the following document excerpt into exactly one of these 8 categories:

Categories:
- Hardware: Issues related to physical devices, computers, servers, networking equipment
- HR Support: Employee-related matters, timecards, leaves, benefits
- Access: Login issues, permissions, account management
- Miscellaneous: General or uncategorized technical issues
- Storage: File storage, cloud storage, data management
- Purchase: Procurement, orders, purchasing processes
- Internal Project: Company-specific initiatives, internal development projects
- Administrative rights: System privileges, admin access, permissions escalation

Respond ONLY with the category name from the list above. Do not include any other text.

Document: {document}
Category:
"""


# =====================================================
# 5. CLASSIFY DOCUMENT USING OLLAMA
# =====================================================

def classify_document(model, document):

    prompt = prompt_template.format(document=document)

    try:

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "think": False,
                "keep_alive": "0",
                "options": {
                    "temperature": 0,
                    "seed": 42,
                    "num_predict": 20
                }
            },
            timeout=300
        )
        response.raise_for_status()

        answer = response.json()["response"].strip()

        # Exact category match first
        for category in categories:
            if answer.lower() == category.lower():
                return category

        # Handle additional text in the response
        # Match only complete category names
        normalized_answer = answer.lower()

        matches = [
            category for category in categories
            if category.lower() in normalized_answer
        ]

        if len(matches) == 1:
            return matches[0]

        return "Invalid"

    except requests.exceptions.RequestException as e:

        print(f"\nOllama connection/API error: {e}")
        return "Error"

    except (KeyError, ValueError) as e:

        print(f"\nInvalid Ollama response: {e}")
        return "Error"


# =====================================================
# 6. PROCESS ONE DATASET
# =====================================================

def process_dataset(input_file):

    print("\n" + "=" * 60)
    print(f"PROCESSING DATASET: {input_file}")
    print("=" * 60)

    input_path = DATA_FOLDER / input_file

    if not input_path.exists():
        print(f"Dataset not found: {input_path}")
        return

    # Load dataset
    df = pd.read_csv(input_path)

    # Check required columns
    required_columns = ["Document", "Topic_group"]

    for column in required_columns:
        if column not in df.columns:
            print(f"Missing required column: {column}")
            return

    # Create separate results folder for each dataset
    dataset_name = input_path.stem

    output_folder = RESULTS_FOLDER / dataset_name
    output_folder.mkdir(parents=True, exist_ok=True)

    results_file = output_folder / "classification_results.csv"
    metrics_file = output_folder / "model_metrics.csv"
    report_file = output_folder / "classification_report.csv"
    confusion_file = output_folder / "confusion_matrices.json"

    # =================================================
    # 7. RUN MODELS
    # =================================================

    results = []

    for model in MODELS:

        column_name = "Predicted_" + model.replace(":", "_")

        # Skip models that have already been classified
        if column_name in df.columns:

            print(f"\nPredictions already exist for {model}.")
            print("Skipping this model.")

            predictions = df[column_name].fillna("Invalid").tolist()

        else:

            predictions = []

            print(f"\nRunning model: {model}")

            for document in tqdm(
                df["Document"],
                desc=f"{model}",
                unit="document"
            ):

                if pd.isna(document) or str(document).strip() == "":
                    predictions.append("Invalid")
                    continue

                prediction = classify_document(
                    model,
                    str(document)
                )

                predictions.append(prediction)

            df[column_name] = predictions

            # Save predictions immediately after model finishes
            df.to_csv(results_file, index=False)

            print(f"Predictions saved: {results_file}")

        # =================================================
        # 8. CALCULATE METRICS
        # =================================================

        y_true = df["Topic_group"].astype(str).str.strip()
        y_pred = pd.Series(predictions).astype(str).str.strip()

        valid_rows = y_true.isin(categories)

        evaluation_true = y_true[valid_rows]
        evaluation_pred = y_pred[valid_rows]

        if len(evaluation_true) == 0:
            print("No valid ground-truth categories found.")
            continue

        metrics = {
            "Dataset": dataset_name,
            "Model": model,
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
            "Invalid Predictions": sum(
                p in ["Invalid", "Error"]
                for p in evaluation_pred
            )
        }

        results.append(metrics)

        # Save metrics after each model
        metrics_df = pd.DataFrame(results)

        metrics_df.to_csv(
            metrics_file,
            index=False
        )

        # =================================================
        # 9. CLASSIFICATION REPORT
        # =================================================

        report = classification_report(
            evaluation_true,
            evaluation_pred,
            labels=categories,
            zero_division=0,
            output_dict=True
        )

        report_df = pd.DataFrame(report).transpose()

        report_df.to_csv(
            report_file
        )

        # =================================================
        # 10. CONFUSION MATRIX
        # =================================================

        cm = confusion_matrix(
            evaluation_true,
            evaluation_pred,
            labels=categories
        )

        confusion_data = {
            "Model": model,
            "Categories": categories,
            "Matrix": cm.tolist()
        }

        # Preserve confusion matrices for other models
        existing_matrices = []

        if confusion_file.exists():
            with open(confusion_file, "r") as f:
                existing_matrices = json.load(f)

        # Replace existing entry for this model
        existing_matrices = [
            item for item in existing_matrices
            if item["Model"] != model
        ]

        existing_matrices.append(confusion_data)

        with open(confusion_file, "w") as f:
            json.dump(existing_matrices, f, indent=4)

        print("\nModel evaluation:")
        print(pd.DataFrame([metrics]).to_string(index=False))

    print("\n" + "=" * 60)
    print(f"COMPLETED DATASET: {dataset_name}")
    print("=" * 60)

    print(f"\nResults saved in: {output_folder}")


# =====================================================
# 11. MAIN PROGRAM
# =====================================================


if __name__ == "__main__":

    RESULTS_FOLDER.mkdir(exist_ok=True)
    DATA_FOLDER.mkdir(exist_ok=True)

    start_time = datetime.now()

    print("\nSTARTING CLASSIFICATION EXPERIMENT")

    # Select datasets interactively
    selected_datasets = select_datasets()

    if not selected_datasets:
        print("No datasets selected. Exiting.")
        exit()

    print("\nSelected datasets:")
    for dataset in selected_datasets:
        print(f"- {dataset.name}")

    print(f"\nModels: {MODELS}")

    # Process selected datasets
    for dataset in selected_datasets:

        process_dataset(dataset.name)

    end_time = datetime.now()

    print("\n" + "=" * 60)
    print("ALL CLASSIFICATION EXPERIMENTS COMPLETED!")
    print(f"Start time: {start_time}")
    print(f"End time: {end_time}")
    print(f"Total duration: {end_time - start_time}")
    print("=" * 60)
