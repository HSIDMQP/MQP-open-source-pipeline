
import pandas as pd

from .config import RESULTS_FOLDER


# =====================================================
# 1. EXPERIMENT RESULT MANAGEMENT
# =====================================================
# This file handles the creation of experiment run folders
# and the storage of overall model comparison results.
#
# Each dataset receives its own results directory, and
# each new experiment is saved in a separate run folder.
# =====================================================


def get_next_run_number(dataset_folder):
    """
    Determine the next available experiment run number.

    Args:
        dataset_folder (Path): Directory associated with a dataset.

    Returns:
        int: Next available run number.
    """

    # Create the dataset results directory if it does not exist.
    dataset_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # Start checking from the first experiment run.
    run_number = 1

    # Continue increasing the run number while a folder
    # with that name already exists.
    while (dataset_folder / f"run{run_number}").exists():
        run_number += 1

    return run_number


# =====================================================
# 2. UPDATE OVERALL MODEL COMPARISON
# =====================================================

def update_overall_comparison(metrics):
    """
    Append the evaluation metrics of a model to the central
    overall comparison CSV file.

    Args:
        metrics (dict): Dictionary containing experiment
                        information and evaluation metrics.
    """

    # Define the location of the overall comparison file.
    overall_file = RESULTS_FOLDER / "overall_comparison.csv"

    # Convert the new model results into a DataFrame.
    new_results = pd.DataFrame([metrics])

    # If previous experiment results exist, append the new
    # results without removing the existing records.
    if overall_file.exists():

        existing_results = pd.read_csv(overall_file)

        updated_results = pd.concat(
            [existing_results, new_results],
            ignore_index=True
        )

    else:

        # Create the comparison file when no previous results exist.
        updated_results = new_results

    # Save the updated comparison results.
    updated_results.to_csv(
        overall_file,
        index=False
    )

    print(f"\nOverall comparison updated: {overall_file}")
