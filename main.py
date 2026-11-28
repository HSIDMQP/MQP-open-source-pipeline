
from datetime import datetime

from src.config import (
    DATA_FOLDER,
    RESULTS_FOLDER,
    MODELS
)

from src.dataset import select_datasets

from src.experiment import process_dataset


# =====================================================
# 1. MAIN PROGRAM
# =====================================================
# This is the entry point of the entire classification project.
#
# It initializes the required directories, allows the user
# to select datasets, and starts the classification experiments.
#
# The actual classification and evaluation operations are
# handled by the functions imported from the src package.
# =====================================================

if __name__ == "__main__":

    # -------------------------------------------------
    # 2. INITIALIZE PROJECT DIRECTORIES
    # -------------------------------------------------

    # Create the data and results directories if they do not
    # already exist.
    DATA_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    # Record the time at which the experiments begin.
    start_time = datetime.now()

    print("\nSTARTING CLASSIFICATION EXPERIMENT")

    # -------------------------------------------------
    # 3. SELECT DATASETS
    # -------------------------------------------------

    # Display the available CSV datasets and allow the user
    # to select which datasets should be processed.
    selected_datasets = select_datasets()

    # Stop the program if no datasets were selected.
    if not selected_datasets:

        print("No datasets selected. Exiting.")
        raise SystemExit(0)

    # Display the selected datasets before starting the experiments.
    print("\nSelected datasets:")

    for dataset in selected_datasets:
        print(f"- {dataset.name}")

    # Display the models that will participate in the experiments.
    print(f"\nModels: {MODELS}")

    # -------------------------------------------------
    # 4. PROCESS SELECTED DATASETS
    # -------------------------------------------------

    # Process each selected dataset independently.
    # The process_dataset function handles all configured models
    # and saves the corresponding evaluation results.
    for dataset in selected_datasets:

        process_dataset(dataset)

    # -------------------------------------------------
    # 5. DISPLAY EXPERIMENT SUMMARY
    # -------------------------------------------------

    # Record the experiment completion time.
    end_time = datetime.now()

    # Display the total experiment duration and completion details.
    print("\n" + "=" * 60)
    print("ALL CLASSIFICATION EXPERIMENTS COMPLETED!")
    print(f"Start time: {start_time}")
    print(f"End time: {end_time}")
    print(f"Total duration: {end_time - start_time}")
    print("=" * 60)

    # Display the location of the overall model comparison file.
    print(
        "\nOverall comparison saved at: "
        f"{RESULTS_FOLDER / 'overall_comparison.csv'}"
    )
