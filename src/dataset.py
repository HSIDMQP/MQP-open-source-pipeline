
from .config import DATA_FOLDER


# =====================================================
# 1. DATASET SELECTION
# =====================================================
# This file handles the selection of datasets that will
# be used in the classification experiments.
#
# It allows users to select individual CSV datasets,
# multiple datasets, or all available datasets.
# =====================================================


def select_datasets():
    """
    Display the available CSV datasets and allow the user
    to select which datasets should be processed.

    Returns:
        list: A list of selected dataset file paths.
    """

    # Find all CSV files located in the data directory.
    available_datasets = sorted(DATA_FOLDER.glob("*.csv"))

    # Stop the selection process if no datasets are available.
    if not available_datasets:

        print("\nNo CSV datasets found in the data folder.")
        return []

    # Display all available datasets with numbered options.
    print("\n" + "=" * 60)
    print("AVAILABLE DATASETS")
    print("=" * 60)

    for i, dataset in enumerate(available_datasets, start=1):
        print(f"{i}. {dataset.name}")

    # Option 0 allows the user to process every available dataset.
    print("\n0. Select all datasets")

    # Continue asking for input until a valid selection is provided.
    while True:

        choice = input(
            "\nSelect dataset number(s), separated by commas: "
        ).strip()

        # Return every available dataset when the user enters 0.
        if choice == "0":
            return available_datasets

        try:

            # Convert the user's comma-separated selections
            # into a list of integer dataset numbers.
            selected_numbers = [
                int(number.strip())
                for number in choice.split(",")
            ]

            # Validate the selected numbers.
            # Duplicate numbers and numbers outside the available
            # dataset range are not accepted.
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

            # Convert the selected numbers into their corresponding
            # dataset file paths and return them.
            return [
                available_datasets[number - 1]
                for number in selected_numbers
            ]

        except ValueError:

            # Handle input that cannot be converted into integers.
            print("Please enter valid numbers.")
