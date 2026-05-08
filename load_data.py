import os
import numpy as np
import pandas as pd
from config import DATA_FOLDER_PATH


def load_fall_2021(data_folder_path=DATA_FOLDER_PATH, **kwargs):
    return load_semester_data('Fall', 2021, data_folder_path, **kwargs)[0]


def load_spring_2021(data_folder_path=DATA_FOLDER_PATH, **kwargs):
    return load_semester_data('Spring', 2021, data_folder_path, **kwargs)[0]


def load_spring_2022(data_folder_path=DATA_FOLDER_PATH, **kwargs):
    return load_semester_data('Spring', 2022, data_folder_path, **kwargs)[0]


def load_fall_2022(data_folder_path=DATA_FOLDER_PATH, **kwargs):
    return load_semester_data('Fall', 2022, data_folder_path, **kwargs)[0]


def load_semester_data(
        semester_name,
        year,
        data_folder_path=DATA_FOLDER_PATH,
        # alternatives: 'activity', 'homework', 'lab_exercise', 'homework_exam_fin_grade'
        feature_group='all',
        normalize=True,
        keep_ID=False
):
    """
    Load the data for a specific semester and year.

    :param semester_name: The name of the semester (e.g., 'Spring', 'Fall').
    :param year: The year of the semester (e.g., 2021, 2022).
    :param data_folder_path: The path to the folder containing the data files.
    :param feature_group: The group of features to load (e.g., 'all', 'activity', 'homework', 'lab_exercise').
    :param normalize: Whether to normalize the assignment scores.
    :param keep_ID: Whether to keep the 'Anonymous ID' column in the returned DataFrame.
    :return: A DataFrame containing the loaded data.
    """
    synthetic = False
    if data_folder_path.lower().find('data_synthesis') != -1 or \
            os.path.dirname(data_folder_path).lower().find('data_synthesis') != -1 or \
            any([feature_group.lower().find(z) != -1 for z in ['synthesis', 'syntheses', 'synthetic']]):
        if feature_group.lower().find('homework') != -1:
            extra_ext = ".csv_synthetic_homework"
            synthetic = True
        else:
            raise ValueError("Invalid feature_group")
    else:
        extra_ext = ""

    if year == 2021 and semester_name == 'Spring':
        file_name = f"{semester_name} {str(year)} Cleaned Data Undergraduate Students Time Series{extra_ext}.csv"
    elif year == 2021 and semester_name == 'Fall':
        file_name = f"{semester_name} {str(year)} Cleaned Data In-Person Students Time Series{extra_ext}.csv"
    elif year == 2022:
        file_name = f"{semester_name} {str(year)} Cleaned Data In-Person Undergraduate{extra_ext}.csv"
    else:
        raise ValueError("Invalid year")

    data_path = os.path.join(data_folder_path, file_name)
    if not os.path.exists(data_path) and synthetic:
        # Try the default folder for synthetic data
        data_path = os.path.join('data_synthesis/', file_name)

    return processing(feature_group, data_path, normalize=normalize, keep_ID=keep_ID), data_path


def processing(feature_group, data_path, normalize=True, keep_ID=False):
    """
    Process the data for a specific semester and year.

    :param feature_group: The group of features to load (e.g., 'all', 'activity', 'homework', 'lab_exercise').
    :param data_path: The path to the data file.
    :param normalize: Whether to normalize the assignment scores.
    :param keep_ID: Whether to keep the 'Anonymous ID' column in the returned DataFrame.
    :return: A DataFrame containing the processed data."""
    print(f"Loading data from {data_path}")
    df_semester = pd.read_csv(data_path, skipfooter=1, engine='python')
    # Including the Points-Possible row with the main dataframe, df, leads to issues, so use this temp dataframe only to normalize the assignment scores
    temp_semester = pd.read_csv(data_path, engine='python')

    assert df_semester.columns[0] == 'Anonymous ID', \
        "The first column is not 'Anonymous ID'"

    # Normalization of assignment scores by dividing raw scores with Points-Possible row
    firstColumn2Use = 1  # df_semester.columns[1]

    assert df_semester.columns[1] in ['Homework 1', 'Activity 2', 'Lab Exercise 1'], \
        "The first column is not one among 'Homework 1', 'Activity 2' and 'Lab Exercise 1'"

    if 'Final' in df_semester.columns:
        lastColumn2Use = df_semester.columns.get_loc('Final')
        # Type conversion to float64
        column_names = [df_semester.columns[i] for i in range(
            firstColumn2Use, lastColumn2Use + 1)]
        df_semester[column_names] = df_semester[column_names].astype(
            'float64')
    else:
        lastColumn2Use = len(df_semester.columns)

    # Normalization
    if normalize:
        df_semester.iloc[:, firstColumn2Use:lastColumn2Use + 1] = (
            temp_semester.iloc[:-1, firstColumn2Use:lastColumn2Use + 1] /
            temp_semester.iloc[-1, firstColumn2Use:lastColumn2Use + 1]).astype('float64')

    if 'Final Grade' in df_semester.columns:
        df_semester = compute_pass_fail(df_semester)

    grade_points_dictionary = get_grade_points_dictionary()

    # Add a column for grade points
    if 'Final Grade' in df_semester.columns:
        df_semester['Grade Points'] = df_semester['Final Grade'].map(
            grade_points_dictionary)

    df_semester = df_semester.dropna()

    feature_names = get_feature_groups(feature_group, keep_ID=keep_ID)

    df_semester = df_semester[feature_names]

    return df_semester


def compute_pass_fail(df):
    df['Pass/Fail'] = (
        (df['Final Grade'] == 'A+') |
        (df['Final Grade'] == 'A') |
        (df['Final Grade'] == 'A-') |
        (df['Final Grade'] == 'B+') |
        (df['Final Grade'] == 'B') |
        (df['Final Grade'] == 'B-') |
        (df['Final Grade'] == 'C+') |
        (df['Final Grade'] == 'C')).astype(int)
    return df


def get_grade_points_dictionary():
    ret = {
        'A+': 4, 'A': 4, 'A-': 3.67,
        'B+': 3.33, 'B': 3, 'B-': 2.67,
        'C+': 2.33, 'C': 2, 'C-': 1.67,
        'D+': 1.33, 'D': 1, 'D-': 0.67,
        'F': 0}
    return ret


def get_grade_points_from_final_grade(final_grade):
    ret = {
        'A+': 4, 'A': 4, 'A-': 3.67,
        'B+': 3.33, 'B': 3, 'B-': 2.67,
        'C+': 2.33, 'C': 2, 'C-': 1.67,
        'D+': 1.33, 'D': 1, 'D-': 0.67,
        'F': 0}
    if final_grade in ret:
        return ret[final_grade]
    else:
        raise ValueError(
            f"Invalid final grade: {final_grade}. Valid grades are: {list(ret.keys())}")


def get_final_grade_from_grade_points(grade_points):
    if grade_points >= 4:
        return 'A'
    elif grade_points > 3.67:
        return 'A'
    elif grade_points > 3.33:
        return 'A-'
    elif grade_points > 3:
        return 'B+'
    elif grade_points > 2.67:
        return 'B'
    elif grade_points > 2.33:
        return 'B-'
    elif grade_points > 2:
        return 'C+'
    elif grade_points > 1.67:
        return 'C'
    elif grade_points > 1.33:
        return 'C-'
    elif grade_points > 1:
        return 'D+'
    elif grade_points > 0.67:
        return 'D'
    elif grade_points > 0:
        return 'D-'
    else:
        return 'F'


def get_final_grade_from_mark(mark):
    if mark >= 92:
        return 'A'
    elif mark >= 90:
        return 'A-'
    elif mark >= 87:
        return 'B+'
    elif mark >= 82:
        return 'B'
    elif mark >= 80:
        return 'B-'
    elif mark >= 77:
        return 'C+'
    elif mark >= 72:
        return 'C'
    elif mark >= 70:
        return 'C-'
    elif mark >= 67:
        return 'D+'
    elif mark >= 62:
        return 'D'
    elif mark >= 60:
        return 'D-'
    elif mark >= 0:
        return 'F'
    else:
        raise ValueError(
            f"Invalid mark: {mark}. Valid marks are: [0, 100]")


def sample_mark_from_final_grade(final_grade):
    if final_grade == 'A':
        return np.random.uniform(92, 100)
    elif final_grade == 'A-':
        return np.random.uniform(90, 92)
    elif final_grade == 'B+':
        return np.random.uniform(87, 90)
    elif final_grade == 'B':
        return np.random.uniform(82, 87)
    elif final_grade == 'B-':
        return np.random.uniform(80, 82)
    elif final_grade == 'C+':
        return np.random.uniform(77, 80)
    elif final_grade == 'C':
        return np.random.uniform(72, 77)
    elif final_grade == 'C-':
        return np.random.uniform(70, 72)
    elif final_grade == 'D+':
        return np.random.uniform(67, 70)
    elif final_grade == 'D':
        return np.random.uniform(62, 67)
    elif final_grade == 'D-':
        return np.random.uniform(60, 62)
    elif final_grade == 'F':
        return np.random.uniform(0, 60)
    else:
        raise ValueError(
            f"Invalid final grade: {final_grade}. Valid grades are: ['A', 'A-', 'B+', 'B', 'B-', 'C+', 'C', 'C-', 'D+', 'D', 'D-', 'F']")


def get_feature_groups(group_name, drop_features=None, keep_ID=False):
    feature_all = [
        'Lab Exercise 1', 'Homework 1', 'Activity 2', 'Lab Exercise 2',
        'Homework 2', 'Activity 3', 'Lab Exercise 3', 'Homework 3',
        'Activity 4', 'Lab Exercise 4', 'Homework 4', 'Activity 5',
        'Lab Exercise 5', 'Homework 5', 'Activity 6', 'Lab Exercise 6',
        'Homework 6', 'Activity 7', 'Lab Exercise 7', 'Homework 7', 'Midterm',
        'Activity 8', 'Lab Exercise 8', 'Homework 8', 'Activity 9',
        'Lab Exercise 9', 'Homework 9', 'Activity 10', 'Lab Exercise 10',
        'Homework 10', 'Activity 11', 'Lab Exercise 11', 'Homework 11',
        'Activity 12', 'Lab Exercise 12', 'Homework 12', 'Activity 13',
        'Lab Exercise 13', 'Homework 13', 'Activity 14', 'Homework 14',
        'Final', 'Final Grade', 'Pass/Fail', 'Grade Points'
    ]

    original_features = [
        'Anonymous ID', "Homework 1", "Homework 2", "Homework 3", "Homework 4",
        "Homework 5", "Homework 6", "Homework 7", "Homework 8", "Homework 9",
        "Homework 10", "Homework 11", "Homework 12", "Homework 13",
        "Homework 14", "Lab Exercise 1", "Lab Exercise 2", "Lab Exercise 3",
        "Lab Exercise 4", "Lab Exercise 5", "Lab Exercise 6", "Lab Exercise 7",
        "Lab Exercise 8", "Lab Exercise 9", "Lab Exercise 10",
        "Lab Exercise 11", "Lab Exercise 12", "Lab Exercise 13", "Activity 2",
        "Activity 3", "Activity 4", "Activity 5", "Activity 6", "Activity 7",
        "Activity 8", "Activity 9", "Activity 10", "Activity 11",
        "Activity 12", "Activity 13", "Activity 14", "Midterm", "Final",
        "Final Grade"
    ]

    features_activity = [
        'Activity 2', 'Activity 3', 'Activity 4', 'Activity 5', 'Activity 6',
        'Activity 7', 'Activity 8', 'Activity 9', 'Activity 10', 'Activity 11',
        'Activity 12', 'Activity 13', 'Activity 14'
    ]

    feature_homework = [
        'Homework 1', 'Homework 2', 'Homework 3', 'Homework 4', 'Homework 5',
        'Homework 6', 'Homework 7', 'Homework 8', 'Homework 9', 'Homework 10',
        'Homework 11', 'Homework 12', 'Homework 13', 'Homework 14'
    ]

    feature_lab_exercise = [
        'Lab Exercise 1', 'Lab Exercise 2', 'Lab Exercise 3', 'Lab Exercise 4',
        'Lab Exercise 5', 'Lab Exercise 6', 'Lab Exercise 7', 'Lab Exercise 8',
        'Lab Exercise 9', 'Lab Exercise 10', 'Lab Exercise 11',
        'Lab Exercise 12', 'Lab Exercise 13'
    ]

    feature_lab_exercise_exam_fin_grade = [
        'Lab Exercise 1', 'Lab Exercise 2', 'Lab Exercise 3', 'Lab Exercise 4',
        'Lab Exercise 5', 'Lab Exercise 6', 'Lab Exercise 7', 'Midterm',
        'Lab Exercise 8', 'Lab Exercise 9', 'Lab Exercise 10',
        'Lab Exercise 11', 'Lab Exercise 12', 'Lab Exercise 13', 'Final',
        'Final Grade', 'Pass/Fail', 'Grade Points'
    ]

    feature_activity_exam_fin_grade = [
        'Activity 2', 'Activity 3', 'Activity 4', 'Activity 5', 'Activity 6',
        'Activity 7', 'Midterm', 'Activity 8', 'Activity 9', 'Activity 10',
        'Activity 11', 'Activity 12', 'Activity 13', 'Activity 14', 'Final',
        'Final Grade', 'Pass/Fail', 'Grade Points'
    ]

    feature_homework_exam_fin_grade = [
        'Homework 1', 'Homework 2', 'Homework 3', 'Homework 4', 'Homework 5',
        'Homework 6', 'Homework 7', 'Midterm', 'Homework 8', 'Homework 9',
        'Homework 10', 'Homework 11', 'Homework 12', 'Homework 13',
        'Homework 14', 'Final', 'Final Grade', 'Pass/Fail', 'Grade Points'
    ]

    feature_exam = ['Midterm', 'Final']

    temp = [
        group_name.lower().find(z)
        for z in ['synthesis', 'syntheses', 'synthetic']
    ]

    for i in range(len(temp)):
        if temp[i] != -1:
            # Drop the name suffix "synthesis", "syntheses" or "synthetic"
            group_name = group_name[:temp[i]]
            group_name = group_name.rstrip('_')
            break

    group_name = group_name.lower().strip()

    if group_name == 'all':
        ret = feature_all
    elif group_name == 'activity':
        ret = features_activity
    elif group_name == 'homework':
        ret = feature_homework
    elif group_name == 'lab_exercise':
        ret = feature_lab_exercise
    elif group_name == 'homework_exam_fin_grade':
        ret = feature_homework_exam_fin_grade
    elif group_name == 'activity_exam_fin_grade':
        ret = feature_activity_exam_fin_grade
    elif group_name == 'lab_exercise_exam_fin_grade':
        ret = feature_lab_exercise_exam_fin_grade
    elif group_name == 'exam':
        ret = feature_exam
    elif group_name == 'original':
        ret = original_features
    else:
        raise ValueError("Invalid group name")

    if drop_features is not None:
        ret = [x for x in ret if x not in drop_features]

    if keep_ID:
        ret = ['Anonymous ID'] + ret

    return ret
