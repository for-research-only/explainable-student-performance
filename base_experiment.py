from collections.abc import Iterable
from multiprocessing import Pool

import dice_ml
import torch
import os
import numpy as np
import pandas as pd
import sklearn

from tqdm import tqdm
import wandb
import dill
import logging
from logging.handlers import RotatingFileHandler

from sklearn.model_selection import cross_validate
from config import (GLOBAL_RANDOM_SEED, LOG_FOLDER_PATH, LOG_MODEL_FOLDER_PATH,
                    SAMPLE_INDEX_FOR_SHAP_PLOT, IMAGE_FOLDER_PATH, TRIVIAL_NUMBER,
                    DEFAULT_SAMPLE_SIZE_SHAP)
from config import PROJECT, TAGS
from mydatasets import Datasets

from utils import (ensure_dir, get_models_filepaths, load_models, save_model,
                   save_models, DEFAULT_TIME_STAMP, log_models, set_time_and_formats,
                   plot_metric_img_helper)
from explain import get_explainer_and_shap_values, shap_single_plot, summary_plot

# Setup logger
logger = logging.getLogger('MyLogger')
logger.setLevel(logging.INFO)
log_file_path = os.path.join(LOG_FOLDER_PATH, 'experiment.log')
ensure_dir(LOG_FOLDER_PATH)

# Setup RotatingFileHandler
# 20 MB per file, keep 20 old copies
handler = RotatingFileHandler(
    log_file_path, maxBytes=1024 * 1024 * 20, backupCount=20)
formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)


class BaseExperiment(Datasets):
    def __init__(self, random_seed=GLOBAL_RANDOM_SEED, use_wandb=False, sweep_config=None):
        super().__init__(random_seed=random_seed)
        self.use_wandb = use_wandb
        type(self)._use_wandb = use_wandb

    @classmethod
    def _experiment_framework(
            cls,
            prepared_datasets=None,
            is_training_phase=True,
            save_models_op=True,
            timestamp=None,
            # If True, a timestamp will be generated,
            # and the given timestamp will be ignored
            auto_gen_timestamp=False,
            folder_path_models='models/',
            random_seed=GLOBAL_RANDOM_SEED,
            show_plots=True,
            save_plots=True,
            logging_on=False,
            save_plot_data=True,
            use_wandb=False,
            config=None,
            experiment_config=None,
            pred_threshold=0.5
    ):
        """Experiment framework for training and testing the model.

        :param prepared_datasets: The prepared datasets for training and testing.
        :param is_training_phase: If True, the model will be trained.
        :param save_models_op: If True, the models will be saved after training.
        :param timestamp: The timestamp to use for saving the models.
        :param auto_gen_timestamp: If True, a timestamp will be generated,
            and the given timestamp will be ignored.
        :param folder_path_models: The folder path to save the models.
        :param random_seed: The random seed to use for training the model.
        :param show_plots: If True, the plots will be shown.
        :param save_plots: If True, the plots will be saved.
        :param logging_on: If True, the models will be logged.
        :param save_plot_data: If True, the plot data will be saved.
        :param use_wandb: If True, wandb will be used for logging.
        :param config: The config for wandb.
        :param experiment_config: The config for the experiment.
        :param pred_threshold: The prediction threshold to use for the model.
        :return models: The models trained.
        :return accuracies: The accuracies of the models.
        :return metrics_train: The training metrics of the models.
        :return mapes: The mean absolute percentage errors of the models. (Deprecated; for regression)
        """
        # Param: save_models_op
        # If True, the models will be saved after training.
        # If False, the models will not be saved.
        # If it equals 1, it assumes that each model is created for a particular time,
        # and it will be save after training.
        use_wandb = cls._use_wandb if hasattr(
            cls, '_use_wandb') else use_wandb

        if use_wandb:
            run = wandb.init(project=PROJECT, tags=TAGS)
            config = run.config

            # Retrieve other parameters for training
            q = cls._params_for_train_func
            prepared_datasets = q['prepared_datasets']
            is_training_phase = q['is_training_phase']
            save_models_op = q['save_models_op']
            folder_path_models = q['folder_path_models']
            random_seed = q['random_seed']
            # parallel = q['parallel']
            auto_gen_timestamp = q['auto_gen_timestamp']
            experiment_config = q.get('experiment_config', None)
        else:
            if 'parameters' in config.keys():  # If the config is a wandb config
                # Retrieve the config from wandb
                config, tmp = config['parameters'], dict()
                for k in config.keys():
                    tmp[k] = config[k].get('values', None)[
                        0]  # Get the first value
                config = tmp  # Overwrite the config
        # In training phase, usually timestamp is None.
        # In evaluation phase, timestamp is provided.
        if auto_gen_timestamp:
            timestamp_to_use, _, _, _ = set_time_and_formats()
        else:
            timestamp_to_use = DEFAULT_TIME_STAMP if timestamp is None else timestamp

        # Experiment ID, model type, and regression flag
        experiment_id, model_type = -1, 'n/a'
        if experiment_config is not None:
            experiment_id = experiment_config['experiment_id']
            model_type = experiment_config['model_type']

        regression_flag = False  # Default: classification
        if experiment_id == 1:
            regression_flag = True

        if use_wandb:
            expID = experiment_id
            txt_reg_or_cls = 'regression' if regression_flag else 'classification'
            wandb.run.tags = wandb.run.tags + (txt_reg_or_cls,)
            wandb.log({
                "timestamp": timestamp_to_use,
                "expID": expID, "model_type": model_type,
                "reg_or_cls": txt_reg_or_cls})

        # Get prepared datasets
        prep_data = prepared_datasets
        X_train = prep_data['X_train']
        y_train = prep_data['y_train']
        X_test = prep_data['X_test']
        y_test = prep_data['y_test']
        if "X_validation" in prep_data.keys():
            X_validation = prep_data['X_validation']
            y_validation = prep_data['y_validation']
        else:
            X_validation = None
            y_validation = None
        if "cv" in prep_data.keys():
            cv = prep_data['cv']
        else:
            cv = None

        # Training and testing the model
        accuracies = []  # Accuracy for classification if specified
        precisions_pass = []
        precisions_fail = []
        recalls_pass = []
        recalls_fail = []
        predictions = []
        models = []
        predictions_train = []
        metrics_train = []
        predictions_valid = []
        metrics_valid = []
        # rmses = []  # Root mean squared errors for regression if specified
        mapes = []  # Mean absolute percentage errors for regression if specified

        if not is_training_phase:  # Load the models
            assert timestamp is not None, "Timestamp must be provided to load models"
            models = cls.load_models_fn(
                timestamp=timestamp,
                folder_models_path=folder_path_models)
            assert len(models) > 0, "No models loaded"

        cls._train_test_or_eval(
            X_train, y_train, X_test, y_test,
            X_validation, y_validation,
            accuracies,
            precisions_pass,
            precisions_fail,
            recalls_pass,
            recalls_fail,
            predictions,
            models,
            predictions_train,
            metrics_train,
            predictions_valid,
            metrics_valid,
            # rmses,
            mapes,
            random_seed,
            is_training_phase=is_training_phase,
            cv=cv,
            config=config,
            experiment_config=experiment_config,
            save_models_op=save_models_op,
            timestamp=timestamp_to_use,
            pred_threshold=pred_threshold
        )

        test_res = accuracies  # Default: classification
        if regression_flag:
            # test_res = rmses  # Regression
            test_res = mapes  # Regression

        # Plot the results
        if show_plots:
            if cv is not None:
                dict_tmp = dict(
                    # Please double check if the models used
                    # the full training data (X_train and X_val)
                    # to compute the accuracies
                    full_train=metrics_train,
                    cv_valid=metrics_valid,
                    test=test_res)
            elif is_training_phase:
                if cls._model_short_name in ['lr']:
                    dict_tmp = dict(
                        # Please double check if the models used
                        # the full training data (X_train and X_val)
                        # to compute the accuracies (if used)
                        full_train=metrics_train,
                        valid=metrics_valid,
                        test=test_res)
                else:
                    dict_tmp = dict(
                        train=metrics_train,
                        valid=metrics_valid,
                        test=test_res)
            else:  # Testing
                dict_tmp = dict(
                    train=metrics_train,
                    valid=metrics_valid,
                    test=test_res)

            plot_metric_img_helper(
                cls._model_full_name,
                dict_tmp,
                config=config,
                use_wandb=use_wandb,
                time_stamp=timestamp_to_use,
                regression_flag=regression_flag,
                # feature_names=prep_data['header'],
                # align_X_by_feature_order=True,
            )
            # Print out dict_tmp
            for key, value in dict_tmp.items():
                print(f"Average scores.\n{key}: {np.array(value).mean()}")

        if experiment_id == 1:
            metrics_dict = dict(
                mapes=mapes,
                precisions_pass=precisions_pass,
                precisions_fail=precisions_fail,
                recalls_pass=recalls_pass,
                recalls_fail=recalls_fail,
                mapes_train=metrics_train,
                mapes_valid=metrics_valid
            )
        else:
            metrics_dict = dict(
                accuracies=accuracies,
                precisions_pass=precisions_pass,
                precisions_fail=precisions_fail,
                recalls_pass=recalls_pass,
                recalls_fail=recalls_fail,
                accuracies_train=metrics_train,
                accuracies_valid=metrics_valid
            )

        # Save plot data
        if save_plot_data:
            plot_data = metrics_dict

            # Add the initial underscore if not present
            timestamp_to_use = f'_{timestamp_to_use}' if not timestamp_to_use.startswith(
                '_') else timestamp_to_use
            plot_data_path = os.path.join(
                LOG_MODEL_FOLDER_PATH,
                timestamp_to_use,
                f'{cls._model_short_name}_plot_data.npy')
            ensure_dir(plot_data_path, is_file_path=True)
            np.save(plot_data_path, plot_data)

        # Save the models
        if is_training_phase and save_models_op and isinstance(save_models_op, bool):
            # If save_models_op is a number, it has a special meaning.
            folder_path_models_update = cls.save_models_fn(
                models,
                folder_path_models,
                timestamp=timestamp_to_use
            )
        elif isinstance(save_models_op, int) and save_models_op == 1:
            folder_path_models_update = os.path.join(
                folder_path_models, cls._model_short_name, timestamp_to_use)

        # Log the results
        if logging_on:
            log_models(models, metrics_dict, cls._model_short_name)

        if use_wandb:
            if experiment_config is not None:
                if experiment_id == 1:
                    pass
            else:
                f = 20  # We only consider the first f features
                max_acc = np.max(accuracies[:f])
                max_acc_train = np.max(metrics_train[:f])
                max_acc_valid = np.max(metrics_valid[:f])
                wandb.log({
                    "weighted_accuracy": max_acc,
                    "mean_accuracy": np.mean(accuracies),
                    "max_acc_train": max_acc_train,
                    "mean_accuracy_train": np.mean(metrics_train),
                    "max_acc_valid": max_acc_valid,
                    "mean_accuracy_valid": np.mean(metrics_valid)
                })
            # Upload the models to wandb
            cls.upload_models_fn(
                model_params_folder_path=folder_path_models_update
            )

            run.finish()

        return models, accuracies, metrics_train, mapes

    @classmethod
    def save_models_fn(
            cls,
            models,
            folder_models_path='models/',
            timestamp=DEFAULT_TIME_STAMP
    ):
        # Save the models
        folder_models_path = os.path.join(
            folder_models_path, cls._model_short_name)

        return save_models(
            models=models,
            folder_models_path=folder_models_path,
            model_type=cls._model_short_name,
            timestamp=timestamp
        )

    @classmethod
    def save_model_fn(
            cls,
            model,
            model_index,
            folder_models_path='models/',
            timestamp=DEFAULT_TIME_STAMP
    ):
        # Save a single model with the given index
        folder_models_path = os.path.join(
            folder_models_path, cls._model_short_name)

        if timestamp is None:
            timestamp = DEFAULT_TIME_STAMP

        return save_model(
            model=model,
            model_type=cls._model_short_name,
            model_index=model_index,
            folder_models_path=folder_models_path,
            timestamp=timestamp
        )

    @classmethod
    def upload_models_fn(
            cls,
            model_params_folder_path,
            upload_data=True
    ):
        """Upload the model parameters to wandb.

        :param model_params_folder_path: The folder path to the model parameters.
        :param upload_data: If True, the data will be uploaded to wandb.
        :return: True if the upload is successful, False otherwise.
        """
        # Get the folder name
        folder_name = os.path.basename(model_params_folder_path)
        # Compress the folder to a gzip file located in temp/
        compressed_model_path = os.path.join(
            'temp', f'{folder_name}.tar.gz')
        ensure_dir(compressed_model_path, is_file_path=True)

        os.system(
            f'tar -czvf {compressed_model_path} {model_params_folder_path}')
        # Upload the compressed model to wandb
        wandb.save(compressed_model_path)
        # Clean up the compressed model
        # os.system(f'rm {compressed_model_path}')
        print(f"Model {f'{folder_name}.tar.gz'} uploaded to wandb.")

        if upload_data:
            # Upload the data to wandb
            data_path = cls.dataset_path
            wandb.save(data_path)
            print(f"Data {data_path} uploaded to wandb.")
        return True

    @classmethod
    def load_models_fn(cls, timestamp, folder_models_path='models/'):
        timestamp = f'_{timestamp}' if not timestamp.startswith(
            '_') else timestamp
        folder_models_path = os.path.join(
            folder_models_path, cls._model_short_name, timestamp)

        return load_models(
            folder_models_path=folder_models_path,
            model_type=cls._model_short_name
        )

    @classmethod
    def get_models_filepaths(cls, timestamp, folder_models_path='models/'):
        timestamp = f'_{timestamp}' if not timestamp.startswith(
            '_') else timestamp
        folder_models_path = os.path.join(
            folder_models_path, cls._model_short_name, timestamp)

        return get_models_filepaths(
            folder_models_path=folder_models_path,
            model_type=cls._model_short_name
        )

    @classmethod
    def explain_model_shap(
            cls,
            model_timestamp,
            num_features_to_consider,
            data_to_generate_explainer,
            data_to_explain,
            header=None,
            sample_index_for_shap_plot=SAMPLE_INDEX_FOR_SHAP_PLOT,
            # show_img=True,
            folder_path=IMAGE_FOLDER_PATH,
            folder_models_path='models/',
            ground_truth=None,
            model_index=None,  # If None, the default value is num_features-1
            pred_threshold=0.5,
            sample_size_shap=None,
    ):
        """
        Explain the model using SHAP values.

        :param model_timestamp: The timestamp of the model to explain.
        :param num_features_to_consider: The number of features to consider for the explanation.
        :param data_to_generate_explainer: The data used to generate the explainer.
        :param data_to_explain: The data to explain.
        :param header: The header of the data to explain.
        :param sample_index_for_shap_plot: The index of the sample to plot.
        :param folder_path: The folder path to save the plots.
        :param folder_models_path: The folder path to the models.
        :param ground_truth: The ground truth labels for the data to explain.
        :param model_index: The index of the model to explain.
        :param pred_threshold: The prediction threshold to use for the model.
        :param sample_size_shap: Number of Monte Carlo samples SHAP uses to
            estimate each Shapley value, passed through to the SHAP
            library as `nsamples`.  When None, falls back to the project
            default DEFAULT_SAMPLE_SIZE_SHAP from config.py (which itself
            is the library's own default until the user overrides it).
        :return: The explainer, the explanation, the single SHAP values, the model,
                 the single results list, the feature importance, and the data to explain.
        """
        # Copy data to avoid modification
        data_to_generate_explainer = data_to_generate_explainer.copy()
        data_to_explain = data_to_explain.copy()
        assert ground_truth is None or data_to_explain.shape[0] == ground_truth.shape[0], \
            "Data and ground truth must have the same number of samples"

        if model_index is None:
            model_index = num_features_to_consider - 1

        models = cls.load_models_fn(
            timestamp=model_timestamp, folder_models_path=folder_models_path)
        # Select the model to explain
        model = models[model_index]

        # Set the prediction threshold. It is used for the prediction.
        model._default_pred_threshold = pred_threshold

        # Slice the data to the number of features
        if cls._model_short_name in ['lr', 'nn']:
            if isinstance(data_to_generate_explainer, np.ndarray):
                data_to_generate_explainer = \
                    data_to_generate_explainer[:, 0:num_features_to_consider]
            else:
                data_to_generate_explainer = \
                    data_to_generate_explainer.iloc[:,
                                                    0:num_features_to_consider]

            if isinstance(data_to_explain, np.ndarray):
                data_to_explain = data_to_explain[:,
                                                  0:num_features_to_consider]
            else:
                data_to_explain = data_to_explain.iloc[:,
                                                       0:num_features_to_consider]

            data_to_explain = pd.DataFrame(
                data_to_explain, columns=header[:num_features_to_consider])
        elif cls._model_short_name in ['rnn']:
            data_to_generate_explainer = data_to_generate_explainer[:,
                                                                    0:num_features_to_consider, :]
            data_to_explain = data_to_explain[:, 0:num_features_to_consider, :]
        else:
            raise ValueError("Model not supported")

        # Resolve the SHAP Monte Carlo sample size once, here, rather than
        # inside the call below.  We use the local `sample_size_shap` when
        # the caller supplied one, otherwise fall back to the config
        # default.  This keeps the call itself short and makes the
        # fallback behaviour obvious for anyone reading the code.
        nsamples_to_use = (
            sample_size_shap if sample_size_shap is not None
            else DEFAULT_SAMPLE_SIZE_SHAP
        )

        explainer, explanation = get_explainer_and_shap_values(
            model_short_name=cls._model_short_name,
            model_to_explain=model,
            train_data=data_to_generate_explainer,
            explain_data=data_to_explain,
            nsamples=nsamples_to_use,
        )

        single_res_list, single_shap_values = list(), list()
        sample_indexes = sample_index_for_shap_plot
        if not isinstance(sample_index_for_shap_plot, Iterable):
            sample_indexes = [sample_index_for_shap_plot] 
        for sample_index in sample_indexes:
            single_res, single_shap_value = cls._plot_single_SHAP(
                data_to_explain, explainer, folder_path, ground_truth, header, model,
                num_features_to_consider, pred_threshold, sample_index, explanation, data_to_generate_explainer)
            single_res_list.append(single_res)
            single_shap_values.append(single_shap_value)

        # Squeeze the shap values and data to explain
        if len(explanation.shape) == 4:
            explanation = explanation[:, :, 0, 0]
        if data_to_explain.ndim == 3:
            data_to_explain = data_to_explain[:, :, 0]

        # Plot the summary plot for the global SHAP values
        summary_plot(explanation, data_to_explain,
                     feature_names=header[:num_features_to_consider],
                     max_display=num_features_to_consider)

        # Calculate the mean absolute SHAP value for each feature
        shap_values_tmp = explanation.values
        mean_abs_shap_values = np.abs(shap_values_tmp).mean(axis=0)

        # Create a DataFrame for feature importance
        feature_importance = pd.DataFrame({
            'Feature': header[:num_features_to_consider],
            'Mean_Absolute_SHAP_Value': mean_abs_shap_values.squeeze()
        })

        # Sort features by their importance
        feature_importance.sort_values(
            by='Mean_Absolute_SHAP_Value', ascending=False, inplace=True)

        return explainer, explanation, single_shap_values, models[
            model_index], single_res_list, feature_importance, data_to_explain

    @classmethod
    def _plot_single_SHAP(cls, data_to_explain, explainer, folder_path, ground_truth, header, model,
                          num_features_to_consider, pred_threshold, sample_index_for_shap_plot, explanation,
                          data_to_generate_explainer=None):
        single_shap_value = explanation[[sample_index_for_shap_plot]]

        if isinstance(data_to_explain, pd.DataFrame):
            single_to_explain = data_to_explain.iloc[sample_index_for_shap_plot, :]
        else:
            single_to_explain = data_to_explain[[
                sample_index_for_shap_plot], :]

        _, y_pred, y_true, y_prob = cls._predict_for_multiple(data_to_generate_explainer, ground_truth, model, pred_threshold)
        base_value = y_prob.mean().item()
        if single_shap_value.base_values is None:
            single_shap_value.base_values = base_value
        # Get the prediction of the sampled case
        # Note: input is data_to_explain, not data_to_generate_explainer
        single_res, y_pred, y_true, y_prob = cls._predict_for_single_sample(data_to_explain, ground_truth, model,
                                                                            sample_index_for_shap_plot, pred_threshold)

        # Plot the SHAP values for the sampled case
        shap_single_plot(
            single_shap_value=single_shap_value,
            explainer=explainer,
            data_to_explain=single_to_explain,
            # show_img=show_img,
            folder_path=folder_path,
            feature_names=header[:num_features_to_consider],
            model_short_name=cls._model_short_name,
            sample_index=sample_index_for_shap_plot,
            single_pred=y_pred,
            single_truth=y_true,
            single_prob=y_prob,
            data_to_generate_explainer=data_to_generate_explainer
        )
        print(f"Predicted class: {y_pred}, Probability: {y_prob}")
        print(f"Ground truth: {y_true}")
        return single_res, single_shap_value

    @classmethod
    def _predict_for_single_sample(cls, data_to_explain, ground_truth, model, sample_index, pred_threshold=0.5):
        """Predict the model for a single sample.

        :param data_to_explain: The data to explain.
        :param ground_truth: The ground truth labels for the data to explain.
        :param model: The model to explain.
        :param sample_index: The index of the sample to explain.
        :param pred_threshold: The prediction threshold to use for the model.
        :return: The prediction, the ground truth, and the probability of the sample.
        """
        single_value = data_to_explain[[sample_index]]
        prediction, probabilities, logits = model.pred_prob_logits(
            X=single_value, threshold=pred_threshold)
        y_pred, y_true = prediction.detach().numpy(
        )[-1].squeeze(), ground_truth[sample_index]
        y_prob = probabilities.detach().numpy()[-1].squeeze()
        single_res = (y_pred, y_true, y_prob)
        return single_res, y_pred, y_true, y_prob

    @classmethod
    def _predict_for_multiple(cls, data_to_explain, ground_truth, model, pred_threshold=0.5):
        """Predict

        :param data_to_explain: The data to explain.
        :param ground_truth: The ground truth labels for the data to explain.
        :param model: The model to explain.
        :param pred_threshold: The prediction threshold to use for the model.
        :return: The prediction, the ground truth, and the probability
        """

        prediction, probabilities, logits = model.pred_prob_logits(
            X=data_to_explain, threshold=pred_threshold)
        y_pred, y_true = prediction.detach().numpy(
        ).squeeze(), ground_truth
        y_prob = probabilities.detach().numpy().squeeze()
        res = (y_pred, y_true, y_prob)
        return res, y_pred, y_true, y_prob

    @classmethod
    def predict(cls, model, X, index=None, to_index_feature=True):
        """
        Predict the model using the given data.

        :param model: The model to predict.
        :param X: The data to predict.
        :param index: The index of the feature to predict.
        :param to_index_feature: If True, the data will be sliced to the index feature.
        :return: The prediction of the model.
        """
        if to_index_feature:
            if cls._model_short_name in ['lr', 'nn']:
                if isinstance(X, np.ndarray):
                    X = X[:, 0:index]
                else:
                    X = X.iloc[:, 0:index]

                X = X.copy()
                ret = model.predict(X)
            elif cls._model_short_name in ['rnn']:
                if isinstance(X, np.ndarray):
                    X = X[:, 0:index, :]
                else:
                    X = X.iloc[:, 0:index, :]
                X = X.copy()
                ret = model.predict(X)
        else:
            X = X.copy()
            ret = model.predict(X)
        return ret

    @classmethod
    def _predict_helper(cls, model, X_train, index, X_test, to_index_feature=True):
        pred_train = cls.predict(model, X_train, index, to_index_feature)
        pred_test = cls.predict(model, X_test, index, to_index_feature)
        return pred_train, pred_test

    @classmethod
    def _build_fit_predict_test(cls, *args, **kwargs):
        if len(args) == 9:
            load_data_from_pkl, X_train, y_train, X_test, \
                X_validation, y_validation, index, random_seed, config = args
            return cls.build_fit_predict_test(
                load_data_from_pkl, X_train, y_train, X_test,
                X_validation, y_validation, index,
                random_seed, config
            )
        elif len(args) == 4:
            load_data_from_pkl, index, arg_pkl_fpath, config = args
            return cls.build_fit_predict_test(
                load_data_from_pkl,
                config=dict(arg_pkl_fpath=arg_pkl_fpath,
                            index=index, config=config)
            )

    @classmethod
    def _train_test_or_eval(
            cls, X_train, y_train, X_test, y_test, X_validation, y_validation,
            accuracies, precisions_pass, precisions_fail,
            recalls_pass, recalls_fail, predictions, models,
            predictions_train, metrics_train,
            predictions_valid=None, metrics_valid=None,
            # rmses=None,
            mapes=None,
            random_seed=GLOBAL_RANDOM_SEED,
            is_training_phase=True,
            cv=None,
            config=None,
            experiment_config=None,
            save_models_op=None,
            timestamp=None,
            pred_threshold=0.5
    ):
        """Train and test the model.

        :param X_train: The training data.
        :param y_train: The training labels.
        :param X_test: The testing data.
        :param y_test: The testing labels.
        :param X_validation: The validation data.
        :param y_validation: The validation labels.
        :param accuracies: The accuracies of the models.
        :param precisions_pass: The precisions of the models for the pass class.
        :param precisions_fail: The precisions of the models for the fail class.
        :param recalls_pass: The recalls of the models for the pass class.
        :param recalls_fail: The recalls of the models for the fail class.
        :param predictions: The predictions of the models.
        :param models: The models to train.
        :param predictions_train: The predictions of the models on the training data.
        :param metrics_train: The training metrics of the models.
        :param predictions_valid: The predictions of the models on the validation data.
        :param metrics_valid: The validation metrics of the models.
        :param mapes: The mean absolute percentage errors of the models. (Deprecated; for regression)
        :param random_seed: The random seed to use for training the model.
        :param is_training_phase: If True, the model will be trained.
        :param cv: The cross-validation object to use for training the model. (Deprecated)
        :param config: The config for the model.
        :param experiment_config: The config for the experiment.
        :param save_models_op: The save models operation.
        :param timestamp: The timestamp to use for saving the models.
        :param pred_threshold: The prediction threshold to use for the model.
        :return: None
        """
        if is_training_phase:
            print("Creating models and making predictions...")
        else:
            model_counter_for_testing = 0
            print("Making predictions...")

        # Experiment Settings
        regression_flag, experiment_id = False, -1

        model = None
        if cv is not None and is_training_phase:
            raise RuntimeError("Cross-validation is not supported yet.")
        else:
            if config is None:
                config_dict = dict()
            else:
                config_dict = {k: v for k, v in config.items()}

            for index in tqdm(range(1, X_train.shape[1] + 1)):
                if not is_training_phase:
                    model = models[model_counter_for_testing]
                    model_counter_for_testing += 1

                model, model_predictions_on_test, _, \
                    model_predictions_on_train, metric_train, \
                    model_predictions_on_valid, metric_valid = \
                    cls.build_fit_predict_test(
                        False, X_train, y_train, X_test,
                        X_validation, y_validation,
                        index, random_seed=random_seed,
                        config=config_dict,
                        model=model,
                        experiment_config=experiment_config,
                        is_training_phase=is_training_phase,
                        pred_threshold=pred_threshold
                    )

                if is_training_phase:
                    # Actually, it refers to the same model
                    models.append(model)
                else:  # Testing phase
                    pass

                predictions.append(model_predictions_on_test)
                predictions_train.append(model_predictions_on_train)
                metrics_train.append(metric_train)

                if predictions_valid is not None:
                    predictions_valid.append(model_predictions_on_valid)
                if metrics_valid is not None:
                    metrics_valid.append(metric_valid)

                # Special case for RNN(GRU)
                y_test_to_use = y_test  # Default

                cls._evaluate_iteration(
                    y_test_to_use, accuracies, precisions_pass,
                    precisions_fail, recalls_pass, recalls_fail,
                    model_predictions_on_test,
                    mapes, regression_flag=regression_flag
                )
        return

    @classmethod
    def build_fit_predict_cv_helper(
            cls, X_train, y_train, X_test,
            random_seed, cv, index, config=None,
            y_train_stack=None, load_datasets_from_pkl=False
    ):
        model, model_predictions_list = None, list()
        model_predictions_list_train = list()

        if cls._model_short_name in ['rnn']:
            # Feature selection is done in the function
            models, model_predictions_list, index, model_predictions_list_train, \
                accuracy_train_list, model_predictions_on_valid, accuracy_valid_list = \
                cls.build_fit_predict_test(
                    load_datasets_from_pkl, X_train, y_train, X_test, cv=cv, index=index,
                    random_seed=random_seed, config=config
                )

            # Use training accuracis of CV because they are computed on
            # the training data that is indexed by "index" to focus on
            # the time step equal to "index".
            accuracy_train = np.mean(accuracy_train_list)
            ret = {
                'estimator': models,
                'test_accuracy': accuracy_valid_list
            }
        else:
            flag = isinstance(X_train, pd.DataFrame)

            if flag:
                X_train = X_train.iloc[:, :index].copy()
                X_test = X_test.iloc[:, :index].copy()
            else:
                X_train, X_test = X_train[:, :index].copy(
                ), X_test[:, :index].copy()

            y_train = y_train.copy()
            input_shape = (X_train.shape[1],)
            model = cls.get_model(random_seed, config, input_shape=input_shape)

            ret = cross_validate(
                model,
                X_train,
                y_train,
                cv=cv,
                scoring=['accuracy'],
                # True for the models to be returned
                return_estimator=True
            )

            estimators = ret['estimator']

            model_predictions_on_test_list = [
                p.predict(X_test) for p in estimators]
            model_predictions_on_train_list = [
                p.predict(X_train) for p in estimators]

            # Concat the model predictions list
            model_predictions_list = np.concatenate(
                model_predictions_on_test_list, axis=0)
            model_predictions_list_train = np.concatenate(
                model_predictions_on_train_list, axis=0)

            # Compute the training accuracy
            accuracy_train = sklearn.metrics.accuracy_score(
                y_train_stack, model_predictions_list_train)

        return model_predictions_list, model, index, model_predictions_list_train, \
            ret, accuracy_train

    @classmethod
    def _evaluate_iteration(
            cls,
            y_test,
            accuracies,
            precisions_pass,
            precisions_fail,
            recalls_pass,
            recalls_fail,
            predictions,
            mapes=None,
            regression_flag=False,
            epsilon=TRIVIAL_NUMBER
    ):
        """Evaluate the model for a single iteration.

        :param y_test: The ground truth labels for the test data.
        :param accuracies: The accuracies of the models.
        :param precisions_pass: The precisions of the models for the pass class.
        :param precisions_fail: The precisions of the models for the fail class.
        :param recalls_pass: The recalls of the models for the pass class.
        :param recalls_fail: The recalls of the models for the fail class.
        :param predictions: The predictions of the models.
        :param mapes: The mean absolute percentage errors of the models. (Deprecated; for regression)
        :param regression_flag: If True, the model is a regression model.
        :param epsilon: A small value to avoid division by zero.
        :return: None
        """
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.detach().numpy()

        if not regression_flag:
            precisions_pass.append(sklearn.metrics.precision_score(
                y_test.copy(), predictions, pos_label=1, zero_division=0))
            recalls_pass.append(sklearn.metrics.recall_score(
                y_test.copy(), predictions, pos_label=1, zero_division=0))
            precisions_fail.append(sklearn.metrics.precision_score(
                y_test.copy(), predictions, pos_label=0, zero_division=0))
            recalls_fail.append(sklearn.metrics.recall_score(
                y_test.copy(), predictions, pos_label=0, zero_division=0))
            accuracies.append(sklearn.metrics.accuracy_score(
                y_test.copy(), predictions))
        else:
            # rmses.append(sklearn.metrics.root_mean_squared_error(
            #     y_test.copy(), predictions.detach().numpy()))
            # Compute Mean Absolute Percentage Error
            spe = (y_test - predictions) / (y_test + epsilon)
            mape = np.abs(spe).mean()
            mapes.append(mape)

    @classmethod
    def explain_model_cf(
            cls,
            X: pd.DataFrame = None,  # Data to generate counterfactuals for
            # Data for creating counterfactual explainer
            train_Xy_dataframe: pd.DataFrame = None,
            model_timestamp=None,
            num_features_to_consider=None,
            continuous_features=None,
            permitted_range=None,
            outcome_name=None,
            # features_to_vary='all',
            folder_models_path='models/',
            model_index=None,  # If None, the default value is num_features-1
            backend='PYT',
            total_CFs=10,
            exp=None,
            pred_threshold=0.5,
    ):
        """
        Generate counterfactuals using DiCE.

        :param X: Data to generate counterfactuals for.
        :param train_Xy_dataframe: Data for creating counterfactual explainer.
        :param model_timestamp: Timestamp of the model to explain.
        :param num_features_to_consider: Number of features to consider.
        :param continuous_features: Continuous features in the dataset.
        :param permitted_range: Permitted range for the features.
        :param outcome_name: Name of the outcome variable.
        :param folder_models_path: Path to the folder containing the models.
        :param model_index: Index of the model to explain.
        :param backend: Backend to use for DiCE.
        :param total_CFs: Total number of counterfactuals to generate.
        :param exp: DiCE explainer object. If None, a new one will be created.
        :param pred_threshold: The decision threshold in the base model's
            probability space.  DiCE's PyTorch gradient backend treats
            0.5 as the class boundary; when pred_threshold differs from
            0.5, we wrap the base model with ThresholdedRNN so that the
            wrapper's 0.5 output corresponds to pred_threshold in the
            original model.  When pred_threshold == 0.5, we take the
            original code path (loading the model by path), so this
            change is backward-compatible with existing callers.
        :return: Tuple of DiCE explanation object and DiCE explainer object.
        """
        if exp is None or model_index is not None:
            # Create a DiCE explainer if it is not provided or model_index is not None.
            # If model_index is not None, the model is loaded from the file.
            train_dataset = train_Xy_dataframe.copy()

            d = dice_ml.Data(dataframe=train_dataset, continuous_features=continuous_features,
                             outcome_name=outcome_name)

            # Get the model object
            if model_index is None:
                model_index = num_features_to_consider - 1

            models_paths = cls.get_models_filepaths(
                timestamp=model_timestamp, folder_models_path=folder_models_path)

            model_path = models_paths[model_index]

            # ---------------------------------------------------------------
            # Threshold handling.
            #
            # When pred_threshold is effectively 0.5 we take the legacy
            # path: hand DiCE the model_path and let it load the base RNN
            # with torch.load.  This preserves the behaviour that existed
            # before the wrapper was introduced.
            #
            # When pred_threshold differs from 0.5 we load the base RNN
            # ourselves, wrap it with ThresholdedRNN, and pass the wrapped
            # object directly to dice_ml.Model via its `model=` argument.
            # DiCE's Model constructor accepts either a path or an
            # in-memory object; using the in-memory object lets us avoid
            # saving the wrapper to disk and re-loading it, which would
            # introduce pickling concerns for a class DiCE doesn't know
            # about.
            # ---------------------------------------------------------------
            # We use a small tolerance for the 0.5 comparison so that
            # callers passing 0.5000001 (e.g. from user input parsing)
            # still hit the fast path.  1e-9 is well below any
            # numerically meaningful threshold distinction.
            if abs(pred_threshold - 0.5) < 1e-9:
                m = dice_ml.Model(model_path=model_path,
                                  backend=backend, func=None)
            else:
                # Lazy import to avoid creating an rnn_torch <-> base_experiment
                # import cycle at module load time.  base_experiment is
                # imported by rnn_torch indirectly (via Experiment), so a
                # top-level import here would be circular.
                from rnn_torch import ThresholdedRNN
                import torch as _torch

                # Load the base RNN exactly as DiCE would have.
                base_model = _torch.load(model_path, weights_only=False)
                base_model.eval()

                # Wrap it.  The wrapper's forward() returns shifted
                # probabilities in (0, 1), which is exactly what DiCE's
                # gradient backend expects.
                wrapped_model = ThresholdedRNN(
                    base_model=base_model, threshold=pred_threshold)
                wrapped_model.eval()

                m = dice_ml.Model(model=wrapped_model,
                                  backend=backend, func=None)

            # Instantiate the DiCE class with data and model object
            exp = dice_ml.Dice(d, m, method="gradient")

        if X is not None:
            # generate counterfactuals
            dice_exp = exp.generate_counterfactuals(X, total_CFs=total_CFs, desired_class="opposite",
                                                    permitted_range=permitted_range)
        else:
            dice_exp = None
        return dice_exp, exp


if __name__ == '__main__':
    print("Finish")
