import json
import re
from copy import deepcopy
import os
from typing import Iterable

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

import wandb
from config import API_KEY, DEFAULT_SAMPLE_SIZE_CF, PROJECT, SAMPLE_INDEXES_FOR_CF, Num_FEATURES_TO_EXPLAIN, GLOBAL_RANDOM_SEED, \
    SAMPLE_INDEX_FOR_SHAP_PLOT, TARGET_NAME
from base_experiment import BaseExperiment
from utils import ensure_dir, set_time_and_formats, get_importance_data


class Experiment(BaseExperiment):
    def __init__(self, random_seed=GLOBAL_RANDOM_SEED, use_wandb=False, sweep_config=None):
        super().__init__(
            random_seed=random_seed,
            use_wandb=use_wandb,
            sweep_config=sweep_config
        )

    @classmethod
    def _train_test_or_eval_model_helper(
            cls,
            years,
            random_seed=GLOBAL_RANDOM_SEED,
            is_training_phase=True,
            save_models_op=True,
            folder_path_models: str = 'models/',
            timestamp=None,
            num_folds=10,
            use_saved_datasets=True,
            use_wandb=False,
            feature_group='all',
            hostname_in_extension=None,  # Hostname included in prickle data file extension name
            pred_threshold=0.5,
            wandb_API_KEY=API_KEY,
            project=PROJECT
    ):
        assert feature_group is not None, "feature_group must be given"

        if use_saved_datasets:
            datasets_dict, _, _ = cls._load_saved_datasets_by_years(
                years=years,
                random_seed=random_seed,
                num_folds=num_folds,
                feature_group=feature_group,
                # Hostname included in prickle data file extension name
                hostname_in_extension=hostname_in_extension
            )
        else:
            datasets_dict, _, _ = cls._get_datasets_by_years(
                years=years, random_seed=random_seed,
                num_folds=num_folds,
                feature_group=feature_group,
                # Hostname included in prickle data file extension name
                hostname_in_extension=hostname_in_extension
            )

        datasets_dict_to_use = datasets_dict[years]
        datasets_dict_to_use['header'] = datasets_dict['header']

        results = cls.train_test_or_eval_models_given_datasets(
            datasets_dict=datasets_dict_to_use,
            is_training_phase=is_training_phase,
            save_models_op=save_models_op,
            folder_path_models=folder_path_models,
            timestamp=timestamp,
            use_wandb=use_wandb,
            pred_threshold=pred_threshold,
            wandb_API_KEY=wandb_API_KEY,
            project=project
        )

        return results

    @classmethod
    def train_test_model_given_years_of_data(
            cls,
            years,
            random_seed=GLOBAL_RANDOM_SEED,
            folder_if_save_models: str = 'models/',
            num_folds=10,
            use_saved_datasets=True,
            use_wandb=False,
            feature_group='all',
            hostname_in_extension=None,  # Hostname included in prickle data file extension name
            wandb_API_KEY=API_KEY,
            project=PROJECT
    ):
        return cls._train_test_or_eval_model_helper(
            years,
            random_seed=random_seed,
            is_training_phase=True,
            folder_path_models=folder_if_save_models,
            num_folds=num_folds,
            use_saved_datasets=use_saved_datasets,
            use_wandb=use_wandb,
            feature_group=feature_group,
            # Hostname included in prickle data file extension name
            hostname_in_extension=hostname_in_extension,
            wandb_API_KEY=wandb_API_KEY,
            project=project
        )

    @classmethod
    def eval_model_given_years_of_data(
            cls,
            years,
            model_timestamp,
            folder_path_models: str = 'models/',
            use_saved_datasets=True,
            feature_group='all',
            hostname_in_extension=None,  # Hostname included in prickle data file extension name
            pred_threshold=0.5
    ):
        return cls._train_test_or_eval_model_helper(
            years,
            is_training_phase=False,
            folder_path_models=folder_path_models,
            timestamp=model_timestamp,
            use_saved_datasets=use_saved_datasets,
            feature_group=feature_group,
            # Hostname included in prickle data file extension name
            hostname_in_extension=hostname_in_extension,
            pred_threshold=pred_threshold
        )

    @classmethod
    def _train_test_or_eval_model_on_given_data(
            cls,
            dataset_dict,
            is_training_phase=True,
            random_seed=GLOBAL_RANDOM_SEED,
            save_models_op=True,
            folder_path_models: str = 'models/',
            timestamp=None,
            use_wandb=False,
            pred_threshold=0.5,
            wandb_API_KEY=API_KEY,
            project=PROJECT
    ):
        if hasattr(cls, '_use_wandb'):
            assert cls._use_wandb == use_wandb, \
                "The given use_wandb is different from the class-level one"

        if use_wandb:
            # Temporarily save the parameters for the train function
            cls._params_for_train_func = dict(
                prepared_datasets=dataset_dict,
                is_training_phase=is_training_phase,
                save_models_op=save_models_op,
                folder_path_models=folder_path_models,
                random_seed=random_seed,
                # If True, a timestamp will be generated,
                # and the given timestamp will be ignored
                auto_gen_timestamp=True,
            )

            if wandb.login(key=wandb_API_KEY):
                sweep_id = wandb.sweep(cls.sweep_config, project=project)

                # Start sweeping
                wandb.agent(sweep_id, cls._experiment_framework,
                            project=project)
            else:
                raise ValueError("WandB login failed")
        else:
            return cls._experiment_framework(
                dataset_dict, is_training_phase=is_training_phase,
                save_models_op=save_models_op,
                folder_path_models=folder_path_models,
                random_seed=random_seed,
                timestamp=timestamp,
                use_wandb=use_wandb,
                pred_threshold=pred_threshold,
                config=cls.sweep_config
            )

    @classmethod
    def eval_model_on_given_data(
            cls,
            dataset_dict,
            model_timestamp,
            folder_path_models: str = 'models/',
            use_wandb=False
    ):
        return cls._experiment_framework(
            dataset_dict, is_training_phase=False,
            folder_path_models=folder_path_models,
            timestamp=model_timestamp,
            use_wandb=use_wandb
        )

    @classmethod
    def train_test_or_eval_models_given_datasets(
            cls,
            datasets_dict,
            is_training_phase=True,
            save_models_op=1,
            folder_path_models='models/',
            timestamp=None,
            use_wandb=False,
            pred_threshold=0.5,
            wandb_API_KEY=None,
            project=None
    ):
        results = {cls._model_short_name: dict()}
        for noise_type in datasets_dict:
            if noise_type not in ['params', 'header']:
                data = datasets_dict[noise_type][cls._model_short_name]
                if is_training_phase:
                    print(
                        f"Train & test the models of {cls._model_full_name} on {noise_type} data")
                else:
                    print(
                        f"Evaluate the models of {cls._model_full_name} on {noise_type} data")
                # Duplicate the data to prevent changes to the original data
                tmp = dict()
                for key in data:
                    if isinstance(data[key], pd.DataFrame):
                        tmp[key] = data[key].copy()
                    elif isinstance(data[key], np.ndarray):
                        tmp[key] = data[key].copy()
                    elif isinstance(data[key], (list, tuple)):
                        tmp[key] = deepcopy(data[key])
                    else:
                        tmp[key] = data[key]

                data_to_use = tmp
                data_to_use['header'] = datasets_dict['header']
                ret = cls._train_test_or_eval_model_on_given_data(
                    data_to_use, is_training_phase=is_training_phase,
                    save_models_op=save_models_op,
                    folder_path_models=folder_path_models,
                    timestamp=timestamp,
                    use_wandb=use_wandb,
                    pred_threshold=pred_threshold,
                    wandb_API_KEY=wandb_API_KEY,
                    project=project
                )

                # accuracies
                if not use_wandb:
                    results[cls._model_short_name][noise_type] = ret[1]
        return results

    @classmethod
    def append_prediction_to_explanation_json_files(
            cls,
            base_folder,
            keywords_to_remove=None,
    ):
        # Extract the time stamp
        pattern = r"_([0-9]{4}_[0-9]{2}_[0-9]{2}_[0-9]{2}_[0-9]{2}_[0-9]{2}\.[0-9]+)/?$"
        base_folder = os.path.normpath(base_folder)
        base_folder_path_splits = base_folder.split(os.path.sep)
        use_last_model, time_found = False, False
        for s in base_folder_path_splits:  # Determine if using the last model by name
            if s.lower().strip() == "use_last_model":
                use_last_model = True
            match = re.search(pattern, s)
            if match and not time_found:
                timestamp, time_found = match.group(1), True
                print("Timestamp found:", timestamp)

        if time_found:
            models = cls.load_models_fn(timestamp)
        else:
            raise RuntimeError("Timestamp not found.")

        importance_data, num_features_to_fpath = get_importance_data(
            base_folder)

        for num_features in sorted(importance_data.keys()):
            json_file = importance_data[num_features]
            test_data = json_file['test_data']

            if isinstance(test_data, list):
                df = pd.DataFrame.from_records(
                    np.array(test_data).squeeze()).iloc[:, :num_features]
            else:
                df = pd.DataFrame.from_dict(
                    test_data)[json_file['feature_names']]

            if use_last_model:
                model = models[-1]
            else:
                model = models[num_features - 1]
            model.eval()
            preds = model.predict(df)
            if isinstance(preds, tuple):
                preds = preds[0]
            preds = preds.reshape([-1, 1]).detach().cpu().tolist()
            json_file['predictions'] = preds
            if keywords_to_remove is not None:
                for k in keywords_to_remove:
                    if k in json_file:
                        del json_file[k]
            with open(num_features_to_fpath[num_features], 'w') as f:
                json.dump(json_file, f)
        return

    @classmethod
    def append_ground_truth_to_explanation_json_files(
            cls,
            years,
            base_folder,
            random_seed=GLOBAL_RANDOM_SEED,
            explain_train_data=False,
            use_saved_datasets=True,
            feature_group='all',
            hostname_in_extension=None,  # Hostname included in prickle data file extension name
            keywords_to_remove=None,
    ):
        # Extract the time stamp
        pattern = r"_([0-9]{4}_[0-9]{2}_[0-9]{2}_[0-9]{2}_[0-9]{2}_[0-9]{2}\.[0-9]+)/?$"
        base_folder = os.path.normpath(base_folder)
        base_folder_path_splits = base_folder.split(os.path.sep)
        use_last_model, time_found = False, False
        for s in base_folder_path_splits:  # Determine if using the last model by name
            if s.lower().strip() == "use_last_model":
                use_last_model = True
            match = re.search(pattern, s)
            if match and not time_found:
                timestamp, time_found = match.group(1), True
                print("Timestamp found:", timestamp)

        if not time_found:
            raise RuntimeError("Timestamp not found.")

        importance_data, num_features_to_fpath = get_importance_data(
            base_folder)

        if use_saved_datasets:
            datasets, header, _ = cls._load_saved_datasets_by_years(
                years=years, random_seed=random_seed, feature_group=feature_group,
                hostname_in_extension=hostname_in_extension)
        else:
            datasets, header, _ = cls._get_datasets_by_years(
                years=years, random_seed=random_seed, feature_group=feature_group,
                hostname_in_extension=hostname_in_extension)
        datasets_dict = datasets[years]
        new_timestamp_to_use, _, _, _ = set_time_and_formats()

        for noise_type in datasets_dict:
            if noise_type != 'params':
                data = datasets_dict[noise_type][cls._model_short_name]
                if explain_train_data:
                    data_to_explain = data['X_train']
                    ground_truth = data['y_train']
                else:
                    data_to_explain = data['X_test']
                    ground_truth = data['y_test']

                print(f"Explain the models of {cls._model_full_name} on {noise_type} "
                      f"{'training' if explain_train_data else 'testing '} data of {years} year(s)")

                for num_features in sorted(importance_data.keys()):
                    json_file = importance_data[num_features]
                    # test_data = np.array(json_file['test_data']).squeeze()

                    json_file['ground_truth'] = ground_truth.tolist()
                    if keywords_to_remove is not None:
                        for k in keywords_to_remove:
                            if k in json_file:
                                del json_file[k]
                    with open(num_features_to_fpath[num_features], 'w') as f:
                        json.dump(json_file, f)

                break
        return True

    @classmethod
    def explain_model_shap_given_years_of_data(
            cls,
            years,
            model_timestamp,
            # -1: Default number of features to explain: Num_FEATURES_TO_EXPLAIN
            num_features_option=-1,
            random_seed=GLOBAL_RANDOM_SEED,
            # show_img=True,
            folder_path_models: str = 'models/',
            explain_train_data=False,
            use_saved_datasets=True,
            feature_group='all',
            hostname_in_extension=None,  # Hostname included in prickle data file extension name
            sample_index_for_shap_plot=SAMPLE_INDEX_FOR_SHAP_PLOT,
            explanation_folder_path='explanations/shap',
            pred_threshold=0.5,
            extra_experiment_config=None,
            sample_size_shap=None,
    ):
        model_index = None  # The index of the model to explain.
        # If None, the model corresponding to number of features considered is used.
        # If -1, the most recent model will be used; it is trained with all features.
        # If the model is trained with all features, it does not matter if model_index is None or -1.

        use_last_model = True if model_index == -1 else False
        use_model_corr_num_features = True if model_index is None else False
        # Model the output folder path
        if model_index == -1 and explanation_folder_path.strip() in ['explanations/shap', 'explanations/shap/']:
            explanation_folder_path = 'explanations/shap/use_last_model'

        if use_saved_datasets:
            datasets, header, _ = cls._load_saved_datasets_by_years(
                years=years, random_seed=random_seed, feature_group=feature_group,
                hostname_in_extension=hostname_in_extension)
        else:
            datasets, header, _ = cls._get_datasets_by_years(
                years=years, random_seed=random_seed, feature_group=feature_group,
                hostname_in_extension=hostname_in_extension)
        datasets_dict = datasets[years]
        new_timestamp_to_use, _, _, _ = set_time_and_formats()

        for noise_type in datasets_dict:
            if noise_type != 'params':
                data = datasets_dict[noise_type][cls._model_short_name]
                if explain_train_data:
                    data_to_explain = data['X_train']
                    ground_truth = data['y_train']
                else:
                    data_to_explain = data['X_test']
                    ground_truth = data['y_test']

                if extra_experiment_config is not None:
                    if "filter_data_by_label" in extra_experiment_config:
                        filter_data_by_label = extra_experiment_config["filter_data_by_label"]
                        if filter_data_by_label is not None:
                            if filter_data_by_label in (-1, 0, 1):
                                filter_data_by_label = filter_data_by_label if filter_data_by_label in (
                                    0, 1) else 0
                                data_to_explain = data_to_explain[ground_truth ==
                                                                  filter_data_by_label]
                                ground_truth = ground_truth[ground_truth ==
                                                            filter_data_by_label]
                                print("Data filtered by label:",
                                      filter_data_by_label)
                            else:
                                raise ValueError(
                                    "Invalid filter_data_by_label")
                print(
                    f"Explain the models of {cls._model_full_name} on {noise_type} "
                    f"{'training' if explain_train_data else 'testing '} data of "
                    f"{years} year(s)")

                df_to_explain = pd.DataFrame(data_to_explain.reshape(
                    [-1, data_to_explain.shape[1]]), columns=header)
                # Basic statistics of the data to explain
                summary = pd.DataFrame({
                    'Mean': df_to_explain.mean(),
                    'Std': df_to_explain.std(),
                    'Min': df_to_explain.min(),
                    'Max': df_to_explain.max()
                }).transpose()

                # Determine the number of features to explain
                if num_features_option is None:
                    num_features_option = 0  # Explain all features step-by-step
                if not isinstance(num_features_option, Iterable):
                    if -1 == num_features_option:  # Use the default number of features to explain
                        # Default number of features to explain
                        if -1 == Num_FEATURES_TO_EXPLAIN:
                            num_features = [data_to_explain.shape[1]]
                        else:
                            num_features = [Num_FEATURES_TO_EXPLAIN]
                    elif 0 < num_features_option:  # Use the number of features to explain in the experiment config
                        num_features = [num_features_option]
                    elif 0 == num_features_option:  # Explain all features step-by-step
                        # For each possible number of features to explain, explain the model
                        num_features_available = data_to_explain.shape[1]
                        num_features = [i for i in
                                        range(1, num_features_available + 1)]  # Explain all features step-by-step
                    else:
                        raise ValueError("Invalid num_features_option")
                else:
                    num_features = num_features_option

                if not isinstance(sample_index_for_shap_plot, Iterable):
                    sample_index_for_shap_plot = [sample_index_for_shap_plot]

                # close_figures = False if len(num_features) == 1 else True
                for num_features_to_explain in num_features:
                    plt.close()
                    print(
                        f"Explain the model with {num_features_to_explain} features")

                    if use_model_corr_num_features:
                        # Model corresponding to the number of features considered
                        model_index = num_features_to_explain - 1
                    elif use_last_model:
                        # The most recent model trained with all features
                        model_index = len(header) - 1

                    # Using SHAP explainer
                    (explainer, shap_values, single_shap_value, model,
                     single_res, feature_importance, data_to_explain_used) = cls.explain_model_shap(
                        model_timestamp=model_timestamp,
                        num_features_to_consider=num_features_to_explain,
                        data_to_generate_explainer=data['X_train'],
                        data_to_explain=data_to_explain,
                        # show_img=show_img,
                        folder_models_path=folder_path_models,
                        header=header,
                        ground_truth=ground_truth,
                        pred_threshold=pred_threshold,
                        sample_index_for_shap_plot=sample_index_for_shap_plot,
                        model_index=model_index,
                        sample_size_shap=sample_size_shap,
                    )

                    file_path = os.path.join(
                        f"{explanation_folder_path}",
                        f"{model_timestamp}",
                        f"{num_features_to_explain}_features_{new_timestamp_to_use}.csv")
                    ensure_dir(file_path)
                    h = header[:num_features_to_explain]
                    s = summary[h]
                    for k, case in enumerate(single_shap_value):
                        tmp = case.values.squeeze()
                        tmp2 = case.abs.values.squeeze()
                        smpl_id = sample_index_for_shap_plot[k]
                        smpl = data_to_explain[smpl_id,
                                               :num_features_to_explain]
                        pred_related = single_res[k]
                        df_pred = pd.DataFrame([pred_related], index=[smpl_id],
                                               columns=['Prediction', 'Truth', 'Probability'])
                        df_shap = pd.DataFrame(tmp.reshape(
                            [1, -1]), index=[smpl_id], columns=h)
                        df_sample = pd.DataFrame(smpl.reshape(
                            [1, num_features_to_explain]), index=[smpl_id], columns=h)
                        df_abs_shap = pd.DataFrame(tmp2.reshape(
                            [1, -1]), index=[smpl_id], columns=h)
                        df_abs_shap_sortd_cols = df_abs_shap.iloc[0].sort_values(
                            ascending=False).index
                        # df_abs_shap_sorted = df_abs_shap[df_abs_shap_sortd_cols]
                        df_abs_shap_sorted = df_shap[df_abs_shap_sortd_cols]
                        df_sample_sorted = df_sample[df_abs_shap_sortd_cols]
                        s_abs_shap_sorted = s[df_abs_shap_sortd_cols]
                        # Save the SHAP values to a file
                        with open(file_path, 'a') as f:
                            # Insert a title
                            f.write(f"Sample Index: {smpl_id}\n")
                            df_pred.to_csv(f, index=True, mode='a')
                            # Insert a title
                            f.write(f"\nSample\n")
                            df_sample.to_csv(f, index=True, mode='a')
                            # Insert a title
                            f.write(f"\nSHAP values\n")
                            df_shap.to_csv(f, index=True, mode='a')
                            # Insert a title
                            f.write(f"\nSorted by Absolute SHAP values\n")
                            df_abs_shap_sorted.to_csv(f, index=True, mode='a')
                            # Insert a title
                            f.write(
                                f"\nElements Sorted by Absolute SHAP values\n")
                            df_sample_sorted.to_csv(f, index=True, mode='a')
                            # Insert a title
                            f.write("\nSummary\n")
                            s_abs_shap_sorted.to_csv(f, index=True, mode='a')
                            f.write("\n")
                    # Insert a title
                    with open(file_path, 'a') as f:
                        f.write(f"Feature Importance\n")
                        feature_importance.copy().transpose().to_csv(f, index=True, mode='a')

                    feature_importance = feature_importance.transpose()
                    # Now, the first row is the header, so we assign it as the columns:
                    feature_importance.columns = feature_importance.iloc[0]
                    # Drop the first row since it is now the header
                    feature_importance = feature_importance[1:].reset_index(
                        drop=True)
                    feature_importance = feature_importance[h]
                    # Save SHAP values
                    shap_values = shap_values.values.copy()
                    feature_names_including_target = h.copy()
                    feature_names_including_target.append(TARGET_NAME)
                    data_to_explain_used = data_to_explain_used.squeeze()
                    data_to_explain_used = np.concatenate(
                        (data_to_explain_used, ground_truth[:, np.newaxis]), axis=1)
                    data_to_explain_used = pd.DataFrame(data_to_explain_used,
                                                        columns=feature_names_including_target)
                    # Produce predictions and save them
                    df = pd.DataFrame(data_to_explain.squeeze())
                    model.eval()
                    preds = model.predict(df)
                    preds = preds.reshape([-1, 1]).detach().cpu().tolist()

                    data_to_save = {
                        "test_data": data_to_explain_used.to_dict('records'),
                        "shap_list": [shap_row for shap_row in shap_values.squeeze().tolist()],
                        "model_type": "classifier",
                        "feature_names": h,  # header
                        "outcome_name": TARGET_NAME,
                        "feature_names_including_target": feature_names_including_target,
                        "summary_importance": feature_importance.to_dict('records'),
                        "predictions": preds
                    }

                    # Save the structured data to a JSON file
                    file_path = os.path.join(
                        f"{explanation_folder_path}",
                        f"{model_timestamp}",
                        f"{num_features_to_explain}_features_{new_timestamp_to_use}.json")

                    with open(file_path, "w") as f:
                        json.dump(data_to_save, f, indent=4)

        return True

    @classmethod
    def explain_model_cf_given_years_of_data(
            cls,
            years,
            model_timestamp,
            # -1: Default number of features to explain: Num_FEATURES_TO_EXPLAIN
            num_features_option=-1,
            random_seed=GLOBAL_RANDOM_SEED,
            folder_path_models: str = 'models/',
            explain_train_data=False,
            use_saved_datasets=True,
            feature_group='all',
            hostname_in_extension=None,  # Hostname included in prickle data file extension name
            # save_explanations=True,
            sample_indices=SAMPLE_INDEXES_FOR_CF,
            total_CFs=DEFAULT_SAMPLE_SIZE_CF,
            explanation_folder_path='explanations/cf',
            pred_threshold=0.5,
    ):
        model_index = None  # The index of the model to explain.
        # If None, the model corresponding to number of features considered is used.
        # If -1, the most recent model will be used; it is trained with all features.
        # If the model is trained with all features, it does not matter if model_index is None or -1.
        compute_global_importance = True

        use_last_model = True if model_index == -1 else False
        use_model_corr_num_features = True if model_index is None else False
        # Model the output folder path
        if model_index == -1 and explanation_folder_path.strip() in ['explanations/cf', 'explanations/cf/']:
            explanation_folder_path = 'explanations/cf/use_last_model'

        if use_saved_datasets:
            datasets, header, _ = cls._load_saved_datasets_by_years(
                years=years, random_seed=random_seed, feature_group=feature_group,
                hostname_in_extension=hostname_in_extension)
        else:
            datasets, header, _ = cls._get_datasets_by_years(
                years=years, random_seed=random_seed, feature_group=feature_group,
                hostname_in_extension=hostname_in_extension)
        datasets_dict = datasets[years]
        new_timestamp_to_use, _, _, _ = set_time_and_formats()

        if not isinstance(sample_indices, list):
            sample_indices = [SAMPLE_INDEXES_FOR_CF]

        for noise_type in datasets_dict:
            if noise_type != 'params':
                data = datasets_dict[noise_type][cls._model_short_name]
                if explain_train_data:
                    data_to_explain = data['X_train']
                    ground_truth = data['y_train']
                else:
                    data_to_explain = data['X_test']
                    ground_truth = data['y_test']
                print(
                    f"Explain the models of {cls._model_full_name} on {noise_type} "
                    f"{'training' if explain_train_data else 'testing '} data of "
                    f"{years} year(s)")

                df_to_explain = pd.DataFrame(data_to_explain.reshape(
                    [-1, data_to_explain.shape[1]]), columns=header)
                # Basic statistics of the data to explain
                summary = pd.DataFrame({
                    'Mean': df_to_explain.mean(),
                    'Std': df_to_explain.std(),
                    'Min': df_to_explain.min(),
                    'Max': df_to_explain.max()
                }).transpose()

                # Determine the number of features to explain
                if -1 == num_features_option:  # Use the default number of features to explain
                    # Default number of features to explain
                    num_features = [Num_FEATURES_TO_EXPLAIN]
                elif 0 < num_features_option:  # Use the number of features to explain in the experiment config
                    num_features = [num_features_option]
                elif 0 == num_features_option:  # Explain all features step-by-step
                    # For each possible number of features to explain, explain the model
                    num_features_available = data_to_explain.shape[1]
                    num_features = [i for i in
                                    range(1, num_features_available + 1)]  # Explain all features step-by-step
                else:
                    raise ValueError("Invalid num_features_option")

                # Preparations
                X_train, y_train = data['X_train'].squeeze(
                ), data['y_train'][:, np.newaxis]
                Xy = np.concatenate((X_train, y_train), axis=1)
                X_test, y_test = data['X_test'].squeeze(), data['y_test']
                outcome_name = "Pass/Fail"
                train_Xy_df = pd.DataFrame(Xy, columns=header + [outcome_name])
                columns = train_Xy_df.columns.to_list()

                features_to_vary = 'all'
                # local_importance_along_t = list()
                # global_importance_along_t = list()

                for num_features_to_explain in num_features:
                    print(
                        f"Explain the model with {num_features_to_explain} features")
                    # Using one counterfactual explainer
                    input_cols = columns[:num_features_to_explain]
                    selected_cols = input_cols + [outcome_name]
                    df_selected = train_Xy_df[selected_cols]
                    continuous_features = input_cols
                    X = df_to_explain.iloc[sample_indices].copy()
                    permitted_range_tmp = dict()
                    for i in input_cols:
                        permitted_range_tmp[i] = [0.0, 1.0]

                    if use_model_corr_num_features:
                        # Model corresponding to the number of features considered
                        model_index = num_features_to_explain - 1
                    elif use_last_model:
                        # The most recent model trained with all features
                        model_index = len(header) - 1

                    dice_exp, exp = cls.explain_model_cf(
                        X=X[input_cols] if not compute_global_importance else None,
                        train_Xy_dataframe=df_selected,
                        model_timestamp=model_timestamp,
                        num_features_to_consider=num_features_to_explain,
                        continuous_features=continuous_features,
                        permitted_range=permitted_range_tmp,
                        outcome_name=outcome_name,
                        # features_to_vary=features_to_vary,
                        folder_models_path=folder_path_models,
                        total_CFs=total_CFs,
                        model_index=model_index,
                        pred_threshold=pred_threshold,
                    )

                    # Save results to a file
                    file_path = os.path.join(
                        f"{explanation_folder_path}",
                        f"{model_timestamp}",
                        f"{num_features_to_explain}_features_{new_timestamp_to_use}.csv")
                    ensure_dir(file_path)

                    if not compute_global_importance:
                        with open(file_path, 'a') as f:
                            for z in range(len(dice_exp.cf_examples_list)):
                                test_instance_df = dice_exp.cf_examples_list[z].test_instance_df
                                # Convert sample_indices[z] to an Index object and set it as the DataFrame's index
                                test_instance_df.index = pd.Index(
                                    [sample_indices[z]])
                                test_instance_df.to_csv(
                                    f, index=True, mode='a')
                                cfs = dice_exp.cf_examples_list[z].final_cfs_df
                                cfs.to_csv(f, index=True, mode='a')
                                f.write("\n")

                    if compute_global_importance:
                        num_cfs_for_global_importance = max(10, total_CFs)
                        num_cfs_for_local_importance = num_cfs_for_global_importance
                        imp_global = exp.global_feature_importance(
                            df_to_explain[input_cols], total_CFs=num_cfs_for_global_importance,
                            permitted_range=permitted_range_tmp)
                        # Extract importance for the individual instances
                        loc_importance = [imp_global.local_importance[i]
                                          for i in sample_indices]
                        global_importance, imp = imp_global.summary_importance, imp_global
                    else:
                        # Using counterfactuals to obtain importance
                        num_cfs_for_local_importance = max(10, total_CFs)
                        imp = exp.local_feature_importance(
                            X[input_cols], total_CFs=num_cfs_for_local_importance,
                            permitted_range=permitted_range_tmp)
                        loc_importance = imp.local_importance

                    # local_importance_along_t.append(imp.local_importance)
                    # global_importance_along_t.append(imp_global.summary_importance)
                    print("Local importance for sample points: ",
                          loc_importance, "\n")
                    if compute_global_importance:
                        print("Global importance: ", global_importance, "\n")

                    # Save the JSON string to a file
                    json_str = imp.to_json()
                    json_obj = json.loads(json_str)
                    json_obj['ground_truth'] = ground_truth.tolist()
                    if 'cf' not in os.path.normpath(explanation_folder_path).split(os.path.sep):
                        json_path = os.path.join(
                            explanation_folder_path, 'cf', model_timestamp,
                            f"{num_features_to_explain}_features_{new_timestamp_to_use}.json")
                    else:
                        json_path = os.path.join(
                            explanation_folder_path, model_timestamp,
                            f"{num_features_to_explain}_features_{new_timestamp_to_use}.json")
                    ensure_dir(json_path)
                    with open(json_path, 'w') as f:
                        json.dump(json_obj, f, indent=4)

                    # Save results to other files for more informative view
                    h = input_cols
                    if compute_global_importance:
                        global_imp = pd.DataFrame(
                            imp_global.summary_importance, index=[0], columns=h)
                    # global_imp = imp.local_importance[0]  # For Debugging Only
                    for k, imp in enumerate(loc_importance):
                        smpl_id = sample_indices[k]
                        smpl = data_to_explain[[smpl_id],
                                               :num_features_to_explain]
                        pred_related, _, _, _ = cls._predict_for_single_sample(
                            data_to_explain[:, :num_features_to_explain], ground_truth, exp.model.model, smpl_id)
                        df_pred = pd.DataFrame([pred_related], index=[smpl_id],
                                               columns=['Prediction', 'Truth', 'Probability'])
                        df_sample = pd.DataFrame(smpl.reshape(
                            [1, num_features_to_explain]), index=[smpl_id], columns=h)
                        loc_imp = pd.DataFrame.from_dict(
                            imp, orient='index').transpose()
                        # Add the index for loc_imp
                        loc_imp.index = [smpl_id]
                        loc_imp_sorted_cols = loc_imp.iloc[0].sort_values(
                            ascending=False).index
                        loc_imp_sorted = loc_imp[loc_imp_sorted_cols]
                        df_sample_sorted = df_sample[loc_imp_sorted_cols]
                        with open(file_path, 'a') as f:
                            # Insert a title
                            f.write(
                                f"Sample Index: {smpl_id}. Number of CFs Planed: {total_CFs}\n")
                            df_pred.to_csv(f, index=True, mode='a')
                            # Insert a title
                            f.write(f"\nSample\n")
                            df_sample.to_csv(f, index=True, mode='a')
                            # Insert a title
                            f.write(
                                f"\nSorted Local Importance. Number of CFs Planed: {num_cfs_for_local_importance}\n")
                            loc_imp_sorted.to_csv(f, index=True, mode='a')
                            # Insert a title
                            f.write(f"\nElements Sorted by Local Importance\n")
                            df_sample_sorted.to_csv(f, index=True, mode='a')

                    if compute_global_importance:
                        with open(file_path, 'a') as f:
                            f.write(
                                f"\nGlobal Importance. Number of CFs per Each: {num_cfs_for_global_importance}\n")
                            if isinstance(global_imp, dict):
                                global_imp = pd.DataFrame.from_dict(
                                    global_imp, orient='index').transpose()
                            elif not isinstance(global_imp, pd.DataFrame):
                                global_imp = pd.DataFrame(global_imp)

                            if global_imp.shape[1] == 1:
                                global_imp.transpose().to_csv(f, index=True, mode='a')
                            else:
                                global_imp.to_csv(f, index=True, mode='a')
        return True

    @classmethod
    def explain_model_cf_plausibility_given_years_of_data(
            cls,
            years,
            model_timestamp,
            # -1: Default number of features to explain: Num_FEATURES_TO_EXPLAIN
            num_features_option=-1,
            random_seed=GLOBAL_RANDOM_SEED,
            folder_path_models: str = 'models/',
            explain_train_data=False,
            use_saved_datasets=True,
            feature_group='all',
            hostname_in_extension=None,  # Hostname included in prickle data file extension name
            save_explanations=True,
            explanation_folder_path='explanations/cf',
            sample_indices=SAMPLE_INDEXES_FOR_CF
    ):
        if use_saved_datasets:
            datasets, header, _ = cls._load_saved_datasets_by_years(
                years=years, random_seed=random_seed, feature_group=feature_group,
                hostname_in_extension=hostname_in_extension)
        else:
            datasets, header, _ = cls._get_datasets_by_years(
                years=years, random_seed=random_seed, feature_group=feature_group,
                hostname_in_extension=hostname_in_extension)
        datasets_dict = datasets[years]
        new_timestamp_to_use, _, _, _ = set_time_and_formats()
        if not isinstance(sample_indices, list):
            sample_indices = [SAMPLE_INDEXES_FOR_CF]

        for noise_type in datasets_dict:
            if noise_type != 'params':
                data = datasets_dict[noise_type][cls._model_short_name]
                if explain_train_data:
                    data_to_explain = data['X_train']
                    ground_truth = data['y_train']
                else:
                    data_to_explain = data['X_test']
                    ground_truth = data['y_test']
                print(
                    f"Explain the models of {cls._model_full_name} on {noise_type} "
                    f"{'training' if explain_train_data else 'testing '} data of "
                    f"{years} year(s)")

                # Determine the number of features to explain
                if -1 == num_features_option:  # Use the default number of features to explain
                    # Default number of features to explain
                    num_features = [Num_FEATURES_TO_EXPLAIN]
                elif 0 < num_features_option:  # Use the number of features to explain in the experiment config
                    num_features = [num_features_option]
                elif 0 == num_features_option:  # Explain all features step-by-step
                    # For each possible number of features to explain, explain the model
                    num_features_available = data_to_explain.shape[1]
                    num_features = [i for i in
                                    range(1, num_features_available + 1)]  # Explain all features step-by-step
                else:
                    raise ValueError("Invalid num_features_option")

                # Preparations
                X_train, y_train = data['X_train'].squeeze(
                ), data['y_train'][:, np.newaxis]
                Xy = np.concatenate((X_train, y_train), axis=1)
                X_test, y_test = data['X_test'].squeeze(), data['y_test']
                outcome_name = "Pass/Fail"
                train_Xy_df = pd.DataFrame(Xy, columns=header + [outcome_name])
                columns = train_Xy_df.columns.to_list()
                X = pd.DataFrame(X_test[sample_indices],
                                 columns=header, index=sample_indices)
                features_to_vary = 'all'
                local_importance_along_t = list()
                global_importance_along_t = list()

                for num_features_to_explain in num_features:
                    print(
                        f"Explain the model with {num_features_to_explain} features")
                    # Using one counterfactual explainer
                    input_cols = columns[:num_features_to_explain]
                    selected_cols = input_cols + [outcome_name]
                    df_selected = train_Xy_df[selected_cols]
                    continuous_features = input_cols

                    permitted_range_tmp = dict()
                    for i in input_cols:
                        permitted_range_tmp[i] = [0.0, 1.0]

                    dice_exp, exp = cls.get_explainer_or_explain_cf(
                        X=X[input_cols],
                        train_Xy_dataframe=df_selected,
                        model_timestamp=model_timestamp,
                        num_features_to_consider=num_features_to_explain,
                        continuous_features=continuous_features,
                        permitted_range=permitted_range_tmp,
                        outcome_name=outcome_name,
                        features_to_vary=features_to_vary,
                        folder_models_path=folder_path_models
                    )

                    if save_explanations:
                        # Save the counterfactuals to a file
                        file_path = os.path.join(
                            f"{explanation_folder_path}",
                            f"{model_timestamp}",
                            f"{num_features_to_explain}_features_{new_timestamp_to_use}.csv")

                        ensure_dir(file_path)
                        with open(file_path, 'a') as f:
                            for z in range(len(dice_exp.cf_examples_list)):
                                test_instance_df = dice_exp.cf_examples_list[z].test_instance_df
                                # Convert sample_indices[z] to an Index object and set it as the DataFrame's index
                                test_instance_df.index = pd.Index(
                                    [sample_indices[z]])
                                test_instance_df.to_csv(
                                    f, index=True, mode='a')
                                cfs = dice_exp.cf_examples_list[z].final_cfs_df
                                cfs.to_csv(f, index=True, mode='a')
                                f.write("\n\n")

                    # Using counterfactuals to obtain importance
                    imp = exp.local_feature_importance(
                        X[input_cols], total_CFs=10)
                    imp_global = exp.global_feature_importance(
                        X_test[input_cols])

                    local_importance_along_t.append(imp.local_importance)
                    global_importance_along_t.append(
                        imp_global.summary_importance)

        return True


if __name__ == '__main__':
    print("Finish")
