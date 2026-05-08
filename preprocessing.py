import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold

from copy import deepcopy
from load_data import load_fall_2021, load_fall_2022, load_spring_2021, load_spring_2022
from config import GLOBAL_RANDOM_SEED, RNN_PADDING_VALUE


def prepare_2021_spring_fall(
        random_seed=GLOBAL_RANDOM_SEED,
        use_skfold=False,
        num_folds=10
):
    return prepare_mxied_semester_data(
        num_semesters_start_2021=2,
        random_seed=random_seed,
        use_skfold=use_skfold,
        num_folds=num_folds)


def prepare_mxied_semester_data(
        # Training and testing data are split from the combined semester data
        num_semesters_start_2021,
        random_seed=GLOBAL_RANDOM_SEED,
        use_skfold=False,
        num_folds=10,
        convert_pd_to_np=False):
    """
    Prepare the training and testing data for the model.

    :param num_semesters_start_2021: The number of semesters to include in the dataset.
    :param random_seed: The random seed for reproducibility.
    :param use_skfold: Whether to use Stratified K-Fold cross-validation.
    :param num_folds: The number of folds for cross-validation.
    :param convert_pd_to_np: Whether to convert pandas DataFrames to numpy arrays.
    :return: A dictionary containing the training and testing data, the header of the dataset, and the original dataset.
    """
    original_dataset = dict()
    # Load the data
    if num_semesters_start_2021 == 2:
        df_spring_2021 = load_spring_2021()
        df_fall_2021 = load_fall_2021()
        df = pd.concat([df_spring_2021, df_fall_2021], ignore_index=True)
        original_dataset['spring_2021'] = df_spring_2021.copy()
        original_dataset['fall_2021'] = df_fall_2021.copy()
    else:
        raise NotImplementedError

    # Set the features and target
    columns_to_drop = ['Final Grade', 'Pass/Fail', 'Grade Points']
    df = df.drop(columns=columns_to_drop, errors='ignore')
    # X = df.iloc[:, 0:df.shape[1]-3]
    X = df
    y = df['Pass/Fail']
    header = X.columns.to_list()

    # Split the data
    X_train_original, X_test_original, y_train_original, y_test_original = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=random_seed)

    if use_skfold:
        # Split the data
        cv = StratifiedKFold(
            n_splits=num_folds, random_state=random_seed, shuffle=True)
        ret = dict(X_train=X_train_original,
                   y_train=y_train_original,
                   X_test=X_test_original,
                   y_test=y_test_original,
                   cv=cv)
    else:
        X_train_original, X_validation_original, y_train_original, y_validation_original = train_test_split(
            X_train_original, y_train_original, stratify=y_train_original, test_size=0.1, random_state=random_seed)

        ret = dict(X_train=X_train_original,
                   y_train=y_train_original,
                   X_test=X_test_original,
                   y_test=y_test_original,
                   X_validation=X_validation_original,
                   y_validation=y_validation_original)

    if convert_pd_to_np:
        ret = {key: value.to_numpy() if isinstance(value, pd.DataFrame)
               else value for key, value in ret.items()}

    return ret, header, original_dataset


def prepare_train_test_data_by_semester_indexs(
        indexes_of_semesters_for_training,
        indexes_of_semesters_for_testing,
        random_seed=GLOBAL_RANDOM_SEED,
        use_skfold=False,
        num_folds=10,
        convert_pd_to_np=False,
        feature_group='all'
):
    """
    Prepare the training and testing data for the model based on semester indexes.

    :param indexes_of_semesters_for_training: The indexes of semesters to include in the training data.
    :param indexes_of_semesters_for_testing: The indexes of semesters to include in the testing data.
    :param random_seed: The random seed for reproducibility.
    :param use_skfold: Whether to use Stratified K-Fold cross-validation.
    :param num_folds: The number of folds for cross-validation.
    :param convert_pd_to_np: Whether to convert pandas DataFrames to numpy arrays.
    :param feature_group: The feature group to use for loading data.
    :return: A dictionary containing the training and testing data, the header of the dataset, and the original dataset.
    """
    data_inclusion_tab = [False, False, False, False]
    data_train_test_tab = [0, 0, 0, 0]  # 0: train, 1: test
    data_loader_tab = [  # Note that the data loader functions are defined in load_data.py
        load_spring_2021, load_fall_2021, load_spring_2022, load_fall_2022
    ]
    data_loader_tab_keys = [
        'spring_2021', 'fall_2021', 'spring_2022', 'fall_2022'
    ]
    data_set = [None, None, None, None]

    for i in indexes_of_semesters_for_training:
        data_inclusion_tab[i] = True
        data_train_test_tab[i] = 0

    for i in indexes_of_semesters_for_testing:
        data_inclusion_tab[i] = True
        data_train_test_tab[i] = 1

    # Load the data
    original_dataset = dict()
    for i, include in enumerate(data_inclusion_tab):
        if include:
            data_set[i] = data_loader_tab[i](feature_group=feature_group)
            original_dataset[data_loader_tab_keys[i]] = data_set[i].copy()
        else:  # Include the data for data analysis
            original_dataset[data_loader_tab_keys[i]] = data_set[i]

    # Combine the data
    train_data, test_data = list(), list()
    for i, flag in enumerate(data_train_test_tab):
        if flag == 0:
            train_data.append(data_set[i])
        elif flag == 1:
            test_data.append(data_set[i])
        else:
            raise ValueError

    df_train = pd.concat(train_data, ignore_index=True)
    df_test = pd.concat(test_data, ignore_index=True)

    columns_to_drop = ['Final Grade', 'Pass/Fail', 'Grade Points']

    # Set the features and target
    assert 'Pass/Fail' in df_train.columns, "Column 'Pass/Fail' must be provided."

    y_train_original = df_train['Pass/Fail']
    y_test_original = df_test['Pass/Fail']

    df_train = df_train.drop(columns=columns_to_drop, errors='ignore')
    df_test = df_test.drop(columns=columns_to_drop, errors='ignore')

    header = df_train.columns.to_list()
    X_train_original = df_train.copy()
    X_test_original = df_test.copy()

    # Split the data
    if use_skfold:
        cv = StratifiedKFold(
            n_splits=num_folds, random_state=random_seed, shuffle=True)
        ret = dict(X_train=X_train_original,
                   y_train=y_train_original,
                   X_test=X_test_original,
                   y_test=y_test_original,
                   cv=cv)

    else:
        X_train_original, X_validation_original, y_train_original, y_validation_original = train_test_split(
            X_train_original, y_train_original, stratify=y_train_original, test_size=0.1, random_state=random_seed)

        ret = dict(X_train=X_train_original,
                   y_train=y_train_original,
                   X_test=X_test_original,
                   y_test=y_test_original,
                   X_validation=X_validation_original,
                   y_validation=y_validation_original)

    if convert_pd_to_np:
        ret = {key: value.to_numpy() if isinstance(value, pd.DataFrame)
               else value for key, value in ret.items()}
    return ret, header, original_dataset


def expand_2nd_dim_of_input_datasets(original_datasets):
    # Copy the dictionary to prevent changes to the original data
    ret = dict()
    for key in original_datasets:
        # Copy the data if it is copiable
        if isinstance(original_datasets[key], pd.DataFrame):
            ret[key] = original_datasets[key].copy()
        elif isinstance(original_datasets[key], np.ndarray):
            ret[key] = original_datasets[key].copy()
        elif isinstance(original_datasets[key], (list, tuple)):
            ret[key] = deepcopy(original_datasets[key])
        else:
            ret[key] = original_datasets[key]

    # Obtain the datasets
    X_train = ret['X_train']
    # y_train = ret['y_train']
    X_test = ret['X_test']
    # y_test = ret['y_test']
    if 'X_validation' in ret.keys():
        X_validation = ret['X_validation']
        y_validation = ret['y_validation']
    else:
        X_validation = None
        y_validation = None

    # Expand the second dimension of input datasets
    X_train = np.expand_dims(X_train, axis=2)
    X_test = np.expand_dims(X_test, axis=2)
    if 'X_validation' in ret.keys():
        X_validation = np.expand_dims(X_validation, axis=2)

    # Update
    ret['X_train'] = X_train
    ret['X_test'] = X_test
    if 'X_validation' in ret.keys():
        ret['X_validation'] = X_validation
        ret['y_validation'] = y_validation

    # Convert the pandas DataFrame to numpy array
    if isinstance(ret['y_train'], pd.Series):
        ret['y_train'] = ret['y_train'].to_numpy()
    if isinstance(ret['y_test'], pd.Series):
        ret['y_test'] = ret['y_test'].to_numpy()
    if 'y_validation' in ret.keys():
        if isinstance(ret['y_validation'], pd.Series):
            ret['y_validation'] = ret['y_validation'].to_numpy()

    return ret


def pad_data(original_datasets, expand_dim=True):
    # Copy the dictionary to prevent changes to the original data
    ret = dict()
    for key in original_datasets:
        # Copy the data if it is copiable
        if isinstance(original_datasets[key], pd.DataFrame):
            ret[key] = original_datasets[key].copy()
        elif isinstance(original_datasets[key], np.ndarray):
            ret[key] = original_datasets[key].copy()
        elif isinstance(original_datasets[key], (list, tuple)):
            ret[key] = deepcopy(original_datasets[key])
        else:
            ret[key] = original_datasets[key]

    # Obtain the datasets
    X_train = ret['X_train']
    y_train = ret['y_train']
    X_test = ret['X_test']
    y_test = ret['y_test']

    # Expand the data
    X_train_exp, y_train_exp = expand_data(X_train, y_train)
    X_test_exp, y_test_exp = expand_data(X_test, y_test)

    if 'X_validation' in ret.keys():
        X_validation = ret['X_validation']
        y_validation = ret['y_validation']
        # Expand the data
        X_valid_exp, y_valid_exp = expand_data(X_validation, y_validation)
    else:
        X_valid_exp = None
        y_valid_exp = None

    # Expand the second dimension of input datasets
    if expand_dim:
        X_train_exp = np.expand_dims(X_train_exp, axis=2)
        X_test_exp = np.expand_dims(X_test_exp, axis=2)
        if 'X_validation' in ret.keys():
            X_valid_exp = np.expand_dims(X_valid_exp, axis=2)

    # Update
    ret['X_train'] = X_train_exp
    ret['y_train'] = y_train_exp
    ret['X_test'] = X_test_exp
    ret['y_test'] = y_test_exp
    if 'X_validation' in ret.keys():
        ret['X_validation'] = X_valid_exp
        ret['y_validation'] = y_valid_exp
    return ret


def expand_data(X, y):
    """
    Expands the data by creating new rows based on subsets of features.

    Parameters:
    - X (pd.DataFrame or np.ndarray): The feature matrix.
    - y (pd.Series or np.ndarray): The target array.

    Returns:
    - Expanded feature matrix and target array, of the same type as the input.
    """
    # Determine if the input is a DataFrame or ndarray
    raise NotImplementedError()
    input_is_dataframe = isinstance(X, pd.DataFrame)

    # If X is a DataFrame, convert to ndarray for uniform processing
    if input_is_dataframe:
        X = X.values
        y = y.values

    # Initialize lists to hold the expanded data
    expanded_X = []
    expanded_y = []

    # Process each example
    for features, target in zip(X, y):
        for n in range(1, len(features) + 1):
            expanded_X.append(features[:n])
            expanded_y.append(target)

    # Pad the expanded features to ensure uniform length
    padded_ext_X = pad_sequences(
        expanded_X, padding='post', dtype=X.dtype, value=RNN_PADDING_VALUE)
    return padded_ext_X, np.array(expanded_y)
