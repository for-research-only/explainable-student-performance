import glob
import json
import re
from multiprocessing import Pool
import os
import joblib
import numpy as np
import pandas as pd

import torch
from tqdm import tqdm
import csv

import plotly.express as px
import plotly.graph_objects as go
import wandb
from scipy.optimize import curve_fit
from config import IMAGE_FOLDER_PATH, LOG_MODEL_FOLDER_PATH

import datetime as dt
import socket
import time as tm
from typing import List, Tuple
from packaging import version


def get_timestamp(time, tformats):
    """
    Get the timestamp in the specified format.

    :param time: Time in seconds since the epoch.
    :param tformats: Format string or list of format strings.
    :return: Formatted timestamp string or list of strings."""
    t = dt.datetime.fromtimestamp(time)
    if isinstance(tformats, (Tuple, List)):
        vals = [t.strftime(z) for z in tformats]
        return vals, dict(zip(vals, tformats))
    else:
        return t.strftime(tformats)


HOSTNAME = socket.gethostname()
TIME_STAMP_FORMAT, TIME_STAMP_FORMAT2 = "_%Y_%m_%d_%H_%M_%S.%f", "_%Y_%m_%d_%H_%M_%S"


def set_time_and_formats():
    """"
    Set the default time and formats for timestamps.

    :return: Default timestamp and formats.
    """
    start_time = tm.time()
    default_time_stamps, default_time_stamps_and_formats = get_timestamp(
        start_time, (TIME_STAMP_FORMAT, TIME_STAMP_FORMAT2)
    )
    default_time_stamp, default_time_stamp2 = default_time_stamps

    return (
        default_time_stamp,
        start_time,
        default_time_stamps,
        default_time_stamps_and_formats,
    )


DEFAULT_TIME_STAMP, START_TIME, DEFAULT_TIME_STAMPS, DEFAULT_TIME_STAMPS_AND_FORMATS = (
    set_time_and_formats()
)


def ensure_dir(file_or_folder_path, is_file_path=True):
    """
    Ensure that the directory for the given file or folder path exists.
    If it doesn't exist, create the directory.

    :param file_or_folder_path: Path to the file or folder.
    :param is_file_path: Flag to indicate if the path is a file path.
    :return: None
    """
    directory = os.path.dirname(file_or_folder_path)
    if is_file_path:
        if not os.path.exists(directory):
            os.makedirs(directory)
    else:
        if not os.path.exists(file_or_folder_path):
            os.makedirs(file_or_folder_path)


def save_model_non_nn(model, file_path, ensure_dir_flag=True):
    if ensure_dir_flag:
        ensure_dir(file_path, is_file_path=True)
    joblib.dump(model, file_path)


def load_model_non_nn(file_path):
    return joblib.load(file_path)


def save_model_keras(model, file_path, ensure_dir_flag=True):
    raise NotImplementedError
    if ensure_dir_flag:
        ensure_dir(file_path, is_file_path=True)
    if isinstance(model, KerasClassifier):
        model = model.model_  # Get the instntiated and compiled Keras Model
    model.save(file_path)


def load_model_keras(file_path):
    raise NotImplementedError
    return load_model(file_path)


def save_model_torch(model, file_path, ensure_dir_flag=True):
    if ensure_dir_flag:
        ensure_dir(file_path, is_file_path=True)
    torch.save(model, file_path)


def load_model_torch(file_path):
    # Automatically pick the safest way to load
    if version.parse(torch.__version__) >= version.parse("2.6"):
        # Allow-list your class so the secure loader accepts it
        model = torch.load(file_path, weights_only=False)   # whole-object load
    else:
        model = torch.load(file_path)                       # legacy behaviour

    return model


def save_model(
        model,
        model_type,
        model_index,
        folder_models_path='models/',
        timestamp_in_save_path=True,
        timestamp=DEFAULT_TIME_STAMP
):
    """
    Save a model to the specified folder.

    :param model: Model to save.
    :param model_type: Type of the model (non_nn, keras, rnn, nn).
    :param model_index: Index of the model.
    :param folder_models_path: Path to the folder where the model will be saved.
    :param timestamp_in_save_path: Flag to include timestamp in the model path.
    :param timestamp: Timestamp for the model file name.
    :return: Path to the folder where the model is saved.
    """
    if model_type in ['non_nn', 'lr', 'knn']:
        save_models_fn = save_model_non_nn
        extension = '.joblib'
    elif model_type == 'keras':
        raise NotImplementedError
        save_models_fn = save_model_keras
        extension = '.keras'
    elif model_type == 'rnn' or model_type == 'nn':
        save_models_fn = save_model_torch
        extension = '.pth'

    if timestamp is None:
        timestamp = DEFAULT_TIME_STAMP

    if timestamp_in_save_path:
        folder_models_path = os.path.join(
            folder_models_path, timestamp)

    i = model_index
    path = os.path.join(folder_models_path,
                        f'model_{str(i)}{extension}')
    ensure_dir(path, is_file_path=True)

    save_models_fn(model, path)
    return folder_models_path


def save_models(
        models,
        folder_models_path,
        model_type,
        timestamp_in_save_path=True,
        timestamp=DEFAULT_TIME_STAMP
):
    """
    Save models to the specified folder.

    :param models: List of models to save.
    :param folder_models_path: Path to the folder where models will be saved.
    :param model_type: Type of the model (non_nn, keras, rnn, nn).
    :param timestamp_in_save_path: Flag to include timestamp in the model path.
    :param timestamp: Timestamp for the model file names.
    :return: Path to the folder where models are saved.
    """
    if model_type in ['non_nn', 'lr', 'knn']:
        save_models_fn = save_model_non_nn
        extension = '.joblib'
    elif model_type == 'keras':
        raise NotImplementedError
        save_models_fn = save_model_keras
        extension = '.keras'
    elif model_type == 'rnn' or model_type == 'nn':
        save_models_fn = save_model_torch
        extension = '.pth'
        # Note: for RNN, variable models is a list of copies of
        # a single model instance (object)

    if timestamp_in_save_path:
        folder_models_path = os.path.join(
            folder_models_path, timestamp)

    # Create a list of model-path pairs
    model_path_pairs, multiprocess_flag = list(), True
    for i, model in enumerate(models):
        if isinstance(model, (list, tuple)):
            multiprocess_flag = False
            p = os.path.join(folder_models_path, f'model_{str(i)}')
            ensure_dir(p, is_file_path=False)
            for z in range(len(model)):
                p = os.path.join(
                    folder_models_path,
                    f'model_{str(i)}',
                    f'{str(z)}{extension}'
                )
                model_path_pairs.append((model[z], p))
        else:
            p = os.path.join(folder_models_path,
                             f'model_{str(i)}{extension}')
            model_path_pairs.append((model, p))
        # Create the directory if it does not exist
        # Avoid problems of creating the same directory multiple times
        # in multiprocessing
        ensure_dir(p, is_file_path=True)

    # Use multiprocessing to save the models
    if multiprocess_flag:
        results = []
        with Pool() as pool:
            for model, path in model_path_pairs:
                # Asynchronous apply
                result = pool.apply_async(save_models_fn, args=(model, path))
                results.append(result)

            print("Saving models...")
            # Wait for all the results to finish
            for result in tqdm(results):
                result.get()
    else:
        for model, path in model_path_pairs:
            save_models_fn(model, path)
    return folder_models_path


def load_models(folder_models_path, model_type):
    """
    Load models from the specified folder.

    :param folder_models_path: Path to the folder containing the models.
    :param model_type: Type of the model (non_nn, keras, rnn, nn).
    :return: List of loaded models.
    """
    if model_type == 'non_nn' or model_type == 'lr':
        load_models_fn = load_model_non_nn
    elif model_type == 'keras':
        raise NotImplementedError
        load_models_fn = load_model_keras
    elif model_type in ['rnn', 'nn']:
        load_models_fn = load_model_torch

    file_pattern = os.path.join(folder_models_path, '*')
    models = []
    files = []
    for file in glob.glob(file_pattern, recursive=False):
        if not os.path.isdir(file):
            files.append(file)

    # Sort the files by the number in the file name
    files.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))

    # Use multiprocessing to load the models
    results = []
    with Pool() as pool:
        for file in files:
            # Synchronous apply
            result = pool.apply_async(load_models_fn, args=(file,))
            results.append(result)

        print("Loading models...")
        # Wait for all the results to finish
        for result in tqdm(results):
            models.append(result.get())

    return models


def get_models_filepaths(folder_models_path, model_type):
    """
    Get the file paths of the models in the specified folder.
    """
    if model_type == 'non_nn' or model_type == 'lr':
        load_models_fn = load_model_non_nn
    elif model_type == 'keras':
        raise NotImplementedError
        load_models_fn = load_model_keras
    elif model_type in ['rnn', 'nn']:
        load_models_fn = load_model_torch

    file_pattern = os.path.join(folder_models_path, '*')
    files = []
    for file in glob.glob(file_pattern, recursive=False):
        if not os.path.isdir(file):
            files.append(file)

    # Sort the files by the number in the file name
    files.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
    return files


def plot_metric_img_helper(
        model_full_name,
        metrics=None,
        data_flag="",
        config=None,
        use_wandb=False,
        time_stamp=DEFAULT_TIME_STAMP,
        regression_flag=False
):
    """
    Plot a metric image using Plotly.

    :param model_full_name: Full name of the model.
    :param metrics: Data to plot (list or array).
    :param data_flag: Optional flag (training, testing, evaluation etc.) for the data.
    :param config: Optional configuration dictionary.
    :param use_wandb: Flag to log the plot to Weights & Biases.
    :param time_stamp: Timestamp for the image file name.
    :param regression_flag: Flag to indicate if the task is regression.
    :return: None
    """
    x_label, txt_exp0 = "Number of Features", 'Number of Features'  # Default x-axis label
    if regression_flag:
        txt = 'MAPE'  # Mean Absolute Percentage Error
        y_limit = [0, 80.0]
        txt_exp0 = 'Mean Absolute Percentage Error'
        y_label = "MAPE"
        plot_fitted_decaying_curve = False
    else:
        txt = 'Accuracies'
        y_limit = [0.4, 1]
        y_label = 'Accuracy'
        plot_fitted_decaying_curve = True

    title = f'{model_full_name} - {txt} - {data_flag} Data. {txt_exp0}'
    title_filename = str(title)

    if config is not None:
        config_dict = ', '.join([f"{k} = {v}" for k, v in config.items()])
        title += f'<br>Hparams: {config_dict}'

    if isinstance(metrics, dict):
        plot_multiple_curves(
            title, metrics, data_flag, log_plot_wandb=use_wandb,
            time_stamp=time_stamp, title_filename=title_filename,
            yrange=y_limit, y_label=y_label, x_label=x_label,
            plot_fitted_decaying_curve=plot_fitted_decaying_curve
        )
    else:
        plot(
            title, metrics, data_flag, log_plot_wandb=use_wandb,
            time_stamp=time_stamp, title_filename=title_filename
        )


def plot(
        title, metrics, data_flag=None, show_img=True, save_img=True,
        folder_path=IMAGE_FOLDER_PATH, y_label='Accuracy',
        timestamp_in_save_path=True,
        time_stamp=DEFAULT_TIME_STAMP,
        log_plot_wandb=False,
        title_filename="plot"
):
    """
    Plot a single curve using Plotly.

    :param title: Title of the plot.
    :param metrics: Data to plot (list or array).
    :param data_flag: Optional flag (training, testing, evaluation etc.) for the data.
    :param show_img: Flag to show the image.
    :param save_img: Flag to save the image.
    :param folder_path: Path to save the image.
    :param y_label: Y-axis label.
    :param timestamp_in_save_path: Flag to include timestamp in the image path.
    :param time_stamp: Timestamp for the image file name.
    :param log_plot_wandb: Flag to log the plot to Weights & Biases.
    :param title_filename: Filename for the saved image.
    :return: None"""
    fig = px.line(y=metrics, title=title)
    fig.update_layout(xaxis_title='Num of Features',
                      yaxis_title=y_label)
    if show_img:
        fig.show(config={"toImageButtonOptions": {"format": "svg"}})

    if save_img:
        if data_flag is None or len(data_flag) == 0:
            data_flag = ""
        else:
            data_flag = f"_{data_flag}"

        if timestamp_in_save_path:
            # Remove the first n underscores
            lstrip_time_stamp = time_stamp.lstrip('_')
            img_path = os.path.join(
                folder_path, f'{title_filename}_{lstrip_time_stamp}{data_flag}.png')
        else:
            img_path = os.path.join(
                folder_path, f'{title_filename}{data_flag}.png')
        ensure_dir(img_path, is_file_path=True)
        fig.write_image(img_path, engine='kaleido')
        print(f"Image saved to {img_path}")

    if log_plot_wandb:
        wandb.log({'acc_plot': fig})


def plot_multiple_curves(
        title, data, data_flag=None, labels=None,
        folder_path=IMAGE_FOLDER_PATH,
        save_img=True,
        timestamp_in_save_path=True,
        log_plot_wandb=False,
        y_label='Accuracy',
        x_label='Number of Features',
        X=None,
        xrange=(0, 42),
        yrange=(0.4, 1),
        title_filename="multiple_curves",
        time_stamp=DEFAULT_TIME_STAMP,
        plot_fitted_decaying_curve=True,
        X_start_index=None,
):
    """
    Plot multiple curves using Plotly.

    :param title: Title of the plot.
    :param data: Data to plot (list of lists or dictionary).
    :param data_flag: Optional flag for the data.
    :param labels: Labels for the curves (if data is a dictionary).
    :param folder_path: Path to save the image.
    :param save_img: Flag to save the image.
    :param timestamp_in_save_path: Flag to include timestamp in the image path.
    :param log_plot_wandb: Flag to log the plot to Weights & Biases.
    :param y_label: Y-axis label.
    :param x_label: X-axis label.
    :param X: X-axis data (optional).
    :param xrange: Range for the x-axis.
    :param yrange: Range for the y-axis.
    :param title_filename: Filename for the saved image.
    :param time_stamp: Timestamp for the image file name.
    :param plot_fitted_decaying_curve: Flag to plot the fitted decaying curve.
    :param X_start_index: Starting index for the X-axis data.
    :return: Plotly figure object.
    """
    if X is None:
        # X = list(range(1, 42))
        length = len(list(data.values())[0])
        if X_start_index is not None:
            X = list(range(X_start_index, length + X_start_index))
        else:
            X = list(range(1, length + 1))

    # Create a figure
    fig, fig_smoothed, winsz = go.Figure(), go.Figure(), 5

    # Add traces for each dataset
    if isinstance(data, dict) and labels is None:
        for label, metrics in data.items():
            fig.add_trace(go.Scatter(y=metrics, x=X, mode='lines', name=label))
            # Smooth the plot with a moving average
            metrics = pd.Series(metrics)
            smoothed = metrics.rolling(window=winsz).mean()
            fig_smoothed.add_trace(
                go.Scatter(y=smoothed, x=X, mode='lines', name=label))
    else:
        for metrics, label in zip(data, labels):
            fig.add_trace(go.Scatter(y=metrics, x=X, mode='lines', name=label))
            smoothed = metrics.rolling(window=winsz).mean()
            fig_smoothed.add_trace(
                go.Scatter(y=smoothed, x=X, mode='lines', name=label))

    if plot_fitted_decaying_curve:
        fig_fitted = fit_and_plot_curve(
            x_data=X, y_data=data, x_label=x_label,
            y_label=y_label, yrange=yrange, xrange=xrange,
            labels=labels, folder_path=folder_path)
        fig_fitted.update_layout(
            title_font=dict(size=20),  # Font size for the title
            xaxis=dict(title_font=dict(size=20), tickfont=dict(
                size=18)),  # X-axis labels and tick font size
            yaxis=dict(title_font=dict(size=20), tickfont=dict(
                size=18)),  # Y-axis labels and tick font size
            legend_title=dict(text='Fitted Curves', font=dict(
                size=20)),  # Legend title font size
            legend=dict(font=dict(size=18), orientation='h',
                        yanchor='bottom', xanchor='center', y=0.02, x=0.5, ),
            yaxis_range=[0.6, 1]
        )
        fig_fitted.show(config={"toImageButtonOptions": {"format": "svg"}})

    # Update layout for the plot
    fig.update_layout(
        title=title,
        title_font=dict(size=20),  # Font size for the title
        xaxis_title='Number of Features (Prefix Length)',
        yaxis_title=y_label,
        xaxis=dict(title_font=dict(size=28), tickfont=dict(
            size=26)),  # X-axis labels and tick font size
        yaxis=dict(title_font=dict(size=28), tickfont=dict(
            size=26)),  # Y-axis labels and tick font size
        legend_title=dict(text='Accuracy Curves', font=dict(
            size=26)),  # Legend title font size
        legend=dict(font=dict(size=26), orientation='h',
                    yanchor='bottom', xanchor='center', y=0.02, x=0.5, ),
        yaxis_range=[0.6, 1]
    )

    fig_smoothed.update_layout(
        title=f"{title} - Smoothed: {winsz}",
        title_font=dict(size=20),  # Font size for the title
        xaxis_title='Number of Features (Prefix Length)',
        yaxis_title=y_label,
        xaxis=dict(title_font=dict(size=28), tickfont=dict(
            size=26)),  # X-axis labels and tick font size
        yaxis=dict(title_font=dict(size=28), tickfont=dict(
            size=26)),  # Y-axis labels and tick font size
        legend_title=dict(text='Legend', font=dict(
            size=26)),  # Legend title font size
        legend=dict(font=dict(size=26), orientation='h',
                    yanchor='bottom', xanchor='center', y=0.02, x=0.5, ),
        yaxis_range=[0.6, 1]
    )

    # Show figure
    fig.show(config={"toImageButtonOptions": {"format": "svg"}})
    fig_smoothed.show(config={"toImageButtonOptions": {"format": "svg"}})

    # Save the figure
    if save_img:
        if data_flag is None or len(data_flag) == 0:
            data_flag = ""
        else:
            data_flag = f"_{data_flag}"

        if timestamp_in_save_path:
            # Remove the first n underscores
            lstrip_time_stamp = time_stamp.lstrip('_')
            img_path = os.path.join(
                folder_path, f'{title_filename}_{lstrip_time_stamp}{data_flag}.png')
            img_path_smoothed = os.path.join(
                folder_path, f'{title_filename}_{lstrip_time_stamp}{data_flag}_smoothed.png')
        else:
            img_path = os.path.join(
                folder_path, f'{title_filename}{data_flag}.png')
            img_path_smoothed = os.path.join(
                folder_path, f'{title_filename}{data_flag}_smoothed.png')

        ensure_dir(img_path, is_file_path=True)
        fig.write_image(img_path, engine='kaleido')
        print(f"Image saved to {img_path}")
        ensure_dir(img_path_smoothed, is_file_path=True)
        fig_smoothed.write_image(img_path_smoothed, engine='kaleido')
        print(f"Image saved to {img_path_smoothed}")

    if log_plot_wandb:
        wandb.log({'metric_plot': fig})
        wandb.log({'metric_plot_smoothed': fig_smoothed})
    return fig, fig_smoothed


def log_models(models, metrics_dict, model_short_name,
               folder_path=LOG_MODEL_FOLDER_PATH,
               time_stamp=DEFAULT_TIME_STAMP):
    """
    Log the models' parameters and performance metrics to a CSV file.

    :param models: List of models to log.
    :param metrics_dict: Dictionary containing performance metrics for each model.
    :param model_short_name: Short name for the model.
    :param folder_path: Path to save the log file.
    :param time_stamp: Timestamp for the log file name.
    :return: None
    """
    log_path = os.path.join(
        folder_path, f'{model_short_name}_{time_stamp}.csv')
    ensure_dir(log_path, is_file_path=True)

    # Open the CSV file for logging
    with open(log_path, 'w', newline='') as file:
        writer = csv.writer(file)

        # Initialize the CSV with headers based on the parameters you expect
        headers = ['Num of Features']  # Common headers
        # Extend the headers with the model-specific metrics
        metric_keys = metrics_dict.keys()
        headers.extend(metric_keys)

        keys = [key for key in models[0].get_params().keys()]
        headers.extend(keys)  # Add all parameter names as headers
        writer.writerow(headers)

        # Walk through each model and log the performance and hyperparameters
        for i, model in enumerate(models):
            # Retrieve metrics for the model
            model_metrics = [metrics_dict[k][i] for k in metric_keys]
            # Retrieve all model parameters
            model_params = model.get_params()
            params = [model_params[key] for key in keys]
            row = [i + 1] + model_metrics + params

            writer.writerow(row)

    print("Models' parameters and performance logged.")


def get_optimizer(name):
    raise NotImplementedError
    if name.lower() == 'adam':
        opt = keras.optimizers.Adam
    elif name.lower() == 'sgd':
        opt = keras.optimizers.SGD
    elif name.lower() == 'rmsprop':
        opt = keras.optimizers.RMSprop
    else:
        raise ValueError(f"Optimizer {name} not supported.")
    return opt


# Define the decaying function that approaches 1.0
def decaying_func(x, a, b):
    return 1 - a * np.exp(-b * x)


# Function to fit the curve and plot the results
def fit_and_plot_curve(
        x_data=None, y_data=None, labels=None,
        xrange=(0, 42),
        yrange=(0.4, 1),
        x_label='Number of Features',
        y_label='Accuracy',
        folder_path=IMAGE_FOLDER_PATH,
        timestamp=DEFAULT_TIME_STAMP
):
    """
    Fit a decaying/increasing function to the data and plot the results.

    :param x_data: X-axis data (e.g., number of features).
    :param y_data: Y-axis data (e.g., accuracies).
    :param labels: Labels for the curves (if y_data is a dictionary).
    :param xrange: Range for the x-axis.
    :param yrange: Range for the y-axis.
    :param x_label: Label for the x-axis.
    :param y_label: Label for the y-axis.
    :param folder_path: Path to save the image.
    :param timestamp: Timestamp for the image file name.
    :return: Plotly figure object.
    """
    # Initial guess for the parameters (a, b)
    initial_guess = [1.0, 1.0]

    # Create an empty figure
    fig = go.Figure()

    if isinstance(y_data, (np.ndarray, list, tuple)):
        # Fit the curve
        params, covariance = curve_fit(
            decaying_func, x_data, y_data, p0=initial_guess)

        # Extract the parameters
        a, b = params
        print(f"Fitted parameters: a={a:0.2f}, b={b:0.2f}")

        # Generate fitted curve data
        x_fitted = np.linspace(min(x_data), max(x_data), 500)
        y_fitted = decaying_func(x_fitted, *params)

        # Add the original data and fitted curve to the plot
        fig.add_trace(go.Scatter(x=x_data, y=y_data, mode='markers',
                                 name='Original data', marker=dict(color='blue')))
        fig.add_trace(go.Scatter(x=x_fitted, y=y_fitted, mode='lines',
                                 name='Fitted curve: $1 - a e^{-bx}$', line=dict(color='red')))

    elif isinstance(y_data, dict):
        if labels is None:
            for label, metrics in y_data.items():
                # Fit the curve
                params, covariance = curve_fit(
                    decaying_func, x_data, metrics, p0=initial_guess)

                # Extract the parameters
                a, b = params
                print(f"Fitted parameters: a={a:0.2f}, b={b:0.2f}")

                # Generate fitted curve data
                x_fitted = np.linspace(min(x_data), max(x_data), 500)
                y_fitted = decaying_func(x_fitted, *params)

                # Format label for legend
                formatted_title = f"{label}: a={a:0.2f}, b={b:0.2f}"

                # Add trace to plot
                fig.add_trace(go.Scatter(x=x_fitted, y=y_fitted,
                                         mode='lines', name=formatted_title))
        else:
            for metrics, label in zip(y_data, labels):
                # Fit the curve
                params, covariance = curve_fit(
                    decaying_func, x_data, metrics, p0=initial_guess)

                # Extract the parameters
                a, b = params
                print(f"Fitted parameters: a={a:0.2f}, b={b:0.2f}")

                # Generate fitted curve data
                x_fitted = np.linspace(min(x_data), max(x_data), 500)
                y_fitted = decaying_func(x_fitted, *params)

                # Format label for legend
                formatted_title = f"{label}: a={a:0.2f}, b={b:0.2f}"

                # Add trace to plot
                fig.add_trace(go.Scatter(x=x_fitted, y=y_fitted,
                                         mode='lines', name=formatted_title))

    # Set axis labels and plot title
    fig.update_layout(
        title=r'$\text{Curve Fitting with Modified Decaying Function: }1 - a e^{-bx}$',
        xaxis_title=x_label,  # X-axis label
        yaxis_title=y_label,  # Y-axis label
        yaxis_range=yrange,  # Y-axis range
        xaxis_range=xrange,  # X-axis range
        legend_title=dict(text='Fitted Curves', font=dict(
            size=20)),  # Legend title font size
        legend=dict(font=dict(size=14), orientation='h',
                    yanchor='bottom', xanchor='center', y=0.02, x=0.5, )
    )

    # Save the plot as an image
    img_path = os.path.join(folder_path, f'fitted_curve_{timestamp}.png')
    ensure_dir(img_path, is_file_path=True)
    fig.write_image(img_path, engine='kaleido')
    print(f"Image saved to {img_path}")
    return fig


def collect_matching_files(directory):
    """
    This function collects files from a directory that match a specific naming pattern.
    The pattern is expected to be in the format: <num_features>_features__<timestamp>.json.
    :param directory: The directory to search for files.

    :return: A dictionary containing the file names and their corresponding paths.
    """
    # Compile the regex pattern.
    pattern = re.compile(
        r"^(\d+)_features__(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}\.\d{6})\.json$"
    )
    matching_files = dict()

    # Iterate over all files in the directory.
    for entry in os.scandir(directory):
        if entry.is_file():
            match = pattern.match(entry.name)
            if match:
                # Extract captured groups if needed.
                num_features = int(match.group(1))
                printout_time = match.group(2)
                file_path = entry.path
                matching_files[num_features] = {
                    'file_name': entry.name,
                    'file_path': file_path,
                    'num_features': num_features,
                    'printout_time': printout_time
                }
    return matching_files


def get_importance_data(base_folder):
    """
    This function collects the importance data from JSON files in the specified directory.

    :param base_folder: The base folder where the JSON files are located.
    :return: A dictionary containing the importance data and a mapping of number of features to file paths.
    """
    files_info = collect_matching_files(base_folder)
    buffer = dict()
    num_features_to_path_dict = dict()

    for key in sorted(files_info.keys()):
        info = files_info[key]
        print("-" * 40)
        print("File Name:", info['file_name'])
        print("File Path:", info['file_path'])
        print("Number of Features:", info['num_features'])
        print("Printout Time:", info['printout_time'])
        num_features = info["num_features"]
        fpath = info['file_path']  # The file to be compared with
        with open(fpath, 'r') as file:
            data = json.load(file)
            buffer[num_features] = data
            num_features_to_path_dict[num_features] = fpath
    return buffer, num_features_to_path_dict


def re_dump_old_pickle():
    """
    This function is used to re-dump old pickles.
    """
    # ---- STEP 0: import pandas ----
    try:
        import pandas as pd
    except ImportError:
        print("Pandas is not installed. Please install it first.")
        return

    import sys
    import types
    import pickle

    # ---- STEP 1: if you can’t install pandas==1.x, inject a fake module so pickle.load works ----
    mod = types.ModuleType("pandas.core.indexes.numeric")
    from pandas.core.indexes.base import Index as _BaseIndex
    for cls in ("NumericIndex", "Int64Index", "Float64Index", "UInt64Index"):
        setattr(mod, cls, _BaseIndex)
    sys.modules["pandas.core.indexes.numeric"] = mod

    # ---- STEP 2: load your old pickle ----
    with open("old_data.pkl", "rb") as fin:
        data = pickle.load(fin)

    # ---- STEP 3: re-dump it under your current pandas/env layout ----
    with open("new_data.pkl", "wb") as fout:
        pickle.dump(data, fout, protocol=pickle.HIGHEST_PROTOCOL)
