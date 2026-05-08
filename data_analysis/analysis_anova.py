import importlib.util
import os
import numpy as np
import pandas as pd
import pingouin as pg
import argparse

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


def basic_analysis2(output_folder=analysis_output_folder):
    datasets, header, original_dataset = \
        Datasets._load_saved_datasets_by_years(
            years='2021-2022',
            use_skfold=False
        )

    # Add semester column for each dataset
    int2semester = dict()
    for i, (key, df) in enumerate(original_dataset.items(), 1):
        df['Semester'] = key
        int2semester[i] = key

    # Concatenate all datasets
    df = pd.concat(original_dataset)

    df = df.drop(columns=['Semester', 'Final Grade'], errors='ignore')
    # Drop the response variable "Pass/Fail" from the dataset
    df = df.drop(columns=['Pass/Fail'], errors='ignore')
    # Drop the unused feature "Grade Points" from the dataset
    df = df.drop(columns=['Grade Points'], errors='ignore')
    assessment_names = df.columns.tolist()

    # Reset the MultiIndex and rename the new index columns appropriately.
    df = df.reset_index()
    df = df.rename(columns={'level_0': 'Semester', 'level_1': 'Student_ID'})

    # Reset Student_ID to be unique across all semesters.
    df['Student_ID'] = np.arange(1, 1 + df.shape[0]).astype(int)

    # Create a mapping: cleaned assessment name -> assessment order number.
    # Using enumerate starting at 1.
    assessment_order = {name: order for order,
                        name in enumerate(assessment_names, start=1)}

    # Convert from wide to long format; this creates a new column 'AssessmentName'.
    df_long = pd.melt(df,
                      id_vars=['Semester', 'Student_ID'],
                      value_vars=assessment_names,
                      var_name='AssessmentName',
                      value_name='Score')

    # Clean the 'AssessmentName' column to ensure it matches the keys in our dictionary.
    # df_long['AssessmentName'] = df_long['AssessmentName'].str.strip().str.lower()

    # Add the 'AssessmentNumber' column by mapping 'AssessmentName' using our dictionary.
    df_long['AssessmentNumber'] = df_long['AssessmentName'].map(
        assessment_order)

    # Now sort the DataFrame by Semester, Student_ID, and AssessmentNumber.
    df_long = df_long.sort_values(
        by=['Semester', 'Student_ID', 'AssessmentNumber']).reset_index(drop=True)
    # Ensure 'Semester' is treated as a categorical variable
    df_long['Semester'] = df_long['Semester'].astype('category')
    # df_long['Semester'] = df_long['Semester'].cat.reorder_categories(
    #     ['fall_2022', 'spring_2022', 'fall_2021', 'spring_2021'], ordered=True)

    # Display the resulting DataFrame.

    aov_mix = pg.mixed_anova(
        data=df_long,
        dv='Score',
        within='AssessmentName',
        between='Semester',
        subject='Student_ID'
    )
    print(aov_mix)
    # Save the results to a CSV file
    # Check if the runtime directory is data_analysis by checking if folder data exists
    path_to_check = os.getcwd()
    if 'data' not in os.listdir(path_to_check):
        output_folder = os.path.join("..", output_folder)
    ensure_dir(output_folder, is_file_path=False)
    aov_mix.to_csv(os.path.join(output_folder, 'anova_results.csv'))
    print(
        f"ANOVA results saved to {os.path.join(output_folder, 'anova_results.csv')}")


def main():
    parser = argparse.ArgumentParser(
        description='Run basic analysis with ANOVA.')
    parser.add_argument('--output_folder', type=str, default=analysis_output_folder,
                        help='Output folder for analysis results')
    args = parser.parse_args()

    basic_analysis2(output_folder=args.output_folder)


if __name__ == "__main__":
    main()
