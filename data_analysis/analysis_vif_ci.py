import argparse
from pathlib import Path
import importlib.util
from matplotlib import pyplot as plt
import pandas as pd
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

import sys
import os
parent = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent)


spec = importlib.util.spec_from_file_location(
    "utils",
    os.path.join(parent, "utils.py"))
utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(utils)
ensure_dir = utils.ensure_dir

spec = importlib.util.spec_from_file_location(
    "mydatasets",
    os.path.join(parent, "mydatasets.py"))
mydatasets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mydatasets)
Datasets = mydatasets.Datasets

analysis_output_folder = 'analysis_output'


def vif_ci(output_folder=analysis_output_folder):
    datasets, header, original_dataset = Datasets._load_saved_datasets_by_years(
        years='2021-2022',
        use_skfold=False
    )

    # Add semester column for each dataset
    for key, df in original_dataset.items():
        df['Semester'] = key

    # Concatenate all datasets
    df = pd.concat(original_dataset)

    df = df.drop(columns=['Semester', 'Final Grade'], errors='ignore')
    # Drop the response variable "Pass/Fail" from the dataset
    df = df.drop(columns=['Pass/Fail'], errors='ignore')
    # Drop the unused feature "Grade Points" from the dataset
    df = df.drop(columns=['Grade Points'], errors='ignore')
    df_with_const = add_constant(df)

    # Check for zero variance (constant columns)
    # print(df.describe())  # Ensure no column has zero standard deviation
    # Save the results to a CSV file
    # Check if the runtime directory is data_analysis by checking if folder data exists
    path_to_check = os.getcwd()
    if 'data' not in os.listdir(path_to_check):
        output_folder = os.path.join("..", output_folder)
    ensure_dir(output_folder, is_file_path=False)
    df.describe().to_csv(os.path.join(output_folder, 'describe.csv'))

    # Calculate VIF
    vif_data = pd.DataFrame()
    vif_data["feature"] = df_with_const.columns
    vif_data["VIF"] = [variance_inflation_factor(df_with_const.values, i)
                       for i in range(df_with_const.shape[1])]

    print(vif_data.round(2))
    # Save the results to a CSV file
    vif_data.round(2).to_csv(os.path.join(output_folder, 'vif.csv'))

    # VIF = 1: No multicollinearity.
    # 1 < VIF < 5: Moderate multicollinearity.
    # VIF > 5: High multicollinearity, which might require attention.

    # Calculate the condition number of the matrix
    df_corr = df.corr()
    # Calculate eigenvalues
    eigenvalues = np.linalg.eigvals(df_corr)

    # Calculate the condition index
    condition_index = np.sqrt(max(eigenvalues) / eigenvalues).round(2)
    # Convert the feature index to feature name
    condition_index = pd.DataFrame(
        condition_index, index=df.columns, columns=['Condition Index'])
    condition_index.index.name = 'Feature'
    print(f"Condition Index: {condition_index}")

    # The largest condition index is called the condition number (in the context of multicollinearity).
    max_condition_index = max(condition_index)
    print(f"Condition Number: {max_condition_index}")

    # Save the results to a CSV file
    pd.DataFrame(condition_index, columns=['Condition Index']).to_csv(
        os.path.join(output_folder, 'condition_index.csv'))


def main():
    # Basic Prompt for running the VIF analysis
    print("Running Variance Inflation Factor (VIF) and Condition Index (CI) analysis...")
    description = (
        "This script calculates the Variance Inflation Factor (VIF) "
        "for the dataset to assess multicollinearity among features. "
        "It also computes the condition index to further analyze the "
        "condition number of the feature matrix."
        "The results are saved in the specified output folder (default: analysis_output in the project folder)."
    )
    print(description)

    # Set argument parser for output folder
    parser = argparse.ArgumentParser(
        description="Run VIF analysis and Condition Index anlysis on the dataset.")
    parser.add_argument(
        '--output_folder',
        type=str,
        default=analysis_output_folder,
        help='Output folder to save the results (default: analysis_output in the project folder).'
    )
    args = parser.parse_args()
    # Run the VIF & CI analysis with the specified output folder
    vif_ci(output_folder=args.output_folder)
    # Print completion message
    print(
        f"VIF and Condition Index analysis completed. Results saved in '{args.output_folder}' folder.")


if __name__ == '__main__':
    main()
