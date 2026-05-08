import os
import numpy as np
import shap
import torch
import matplotlib.pyplot as plt
from config import DEFAULT_SAMPLE_SIZE_SHAP, IMAGE_FOLDER_PATH

from utils import DEFAULT_TIME_STAMP

plt.ioff()  # Turn off interactive mode


def get_explainer_and_shap_values(
        model_short_name,
        model_to_explain,
        train_data,
        explain_data,
        # feature_names=None
        nsamples=DEFAULT_SAMPLE_SIZE_SHAP,
):
    """
    Get the explainer and shap values for the model to explain.

    :param model_short_name: Short name of the model to explain.
    :param model_to_explain: The model to explain.
    :param train_data: The training data used to fit the model.
    :param explain_data: The data to explain.
    :param nsamples: Number of samples to use for the explainer.
    :return: The explainer and shap values.
    """
    # Get the explainer
    if model_short_name == 'lr':
        explainer = shap.LinearExplainer(
            model_to_explain,
            train_data
        )
    elif model_short_name == 'rnn':
        if isinstance(train_data, np.ndarray):
            train_data = torch.tensor(train_data, dtype=torch.float32)
        if isinstance(explain_data, np.ndarray):
            explain_data = torch.tensor(explain_data, dtype=torch.float32)
        explainer = shap.GradientExplainer(
            model_to_explain,
            train_data
        )

    # Get the shap values
    # For GradientExplainer, sample size is 200 by default.
    shap_values = explainer(explain_data, nsamples)

    return explainer, shap_values


def shap_single_plot(
        single_shap_value,
        explainer,
        data_to_explain,
        # model_to_explain=None,
        # show_img=True,
        folder_path=IMAGE_FOLDER_PATH,
        timestamp_in_save_path=True,
        # plot_show_duration=5,
        feature_names=None,
        time_stamp=DEFAULT_TIME_STAMP,
        model_short_name=None,
        # shap_value_round_to=2
        sample_index=None,
        single_pred=None,
        single_truth=None,
        single_prob=None,
        data_to_generate_explainer=None
):
    """
    Plot the shap values for a single sample.

    :param single_shap_value: The shap values for the single sample.
    :param explainer: The explainer used to get the shap values.
    :param data_to_explain: The data to explain.
    :param model_to_explain: The model to explain.
    :param show_img: Whether to show the image.
    :param folder_path: The folder path to save the image.
    :param timestamp_in_save_path: Whether to include the timestamp in the save path.
    :param plot_show_duration: The duration to show the plot.
    :param feature_names: The feature names.
    :param time_stamp: The timestamp to use in the save path.
    :param model_short_name: The short name of the model to explain.
    :param shap_value_round_to: The number of decimal places to round the shap values to.
    :param sample_index: The index of the sample.
    :param single_pred: The predicted value for the sample.
    :param single_truth: The true value for the sample.
    :param single_prob: The probability of the sample.
    :param data_to_generate_explainer: The data to generate the explainer.
    :return: None
    """
    if isinstance(explainer, shap.GradientExplainer):
        # Get the model to explain
        model_to_explain = explainer.explainer.model
        # Set model to evaluation mode
        model_to_explain.eval()

        # Get the model's output for the background data
        # Treat the whole dataset as the background data
        if isinstance(model_to_explain, torch.nn.Module) and model_short_name == 'rnn':
            if data_to_explain.ndim == 2:
                data_to_explain = data_to_explain[:, :, np.newaxis]

        with torch.no_grad():
            background_predictions = model_to_explain(data_to_explain)

        # Calculate the expected value (mean of the predictions)
        # expected_value = background_predictions.mean().item()
        # row_vals, row_ev, *_ = explainer.explain_row(data_to_generate_explainer[0])
        # single_shap_value.base_values = expected_value
        single_shap_value.feature_names = feature_names
    else:
        expected_value = explainer.expected_value

    # Squeeze the shap value
    if len(single_shap_value.shape) == 4:
        single_shap_value = single_shap_value[:, :, -1, 0]

    num_features = single_shap_value.shape[1]
    single_prob = np.round(single_prob, 2)

    # Change the shape to 1D
    single_shap_value_tmp = single_shap_value[0, :]
    if len(single_shap_value_tmp.shape) == 2:
        single_shap_value_tmp = single_shap_value[0, :, 0]

    plt.figure()
    shap.plots.waterfall(single_shap_value_tmp, show=False)
    title = (f"Num Features: {str(num_features)}. Sample Index: {sample_index}. "
             f"Pred: {single_pred}. Truth: {single_truth}.")
    #title = (f"Num Features: {str(num_features)}. Sample Index: {sample_index}. "
    #         f"Pred: {single_pred}. Truth: {single_truth}. Prob: {single_prob:.2f}")
    plt.title(title)
    plt.tight_layout()

    # if show_img:
    #     fig.show()

    # Save the force plot
    suffix = f"_num_fe_{num_features}_sample_{sample_index}_pred_{single_pred}_truth_{single_truth}_prob_{single_prob:.2f}"
    if timestamp_in_save_path:
        img_path = os.path.join(
            folder_path, f'force_plot_{time_stamp}{suffix}.png')
    else:
        img_path = os.path.join(folder_path, f'force_plot{suffix}.png')
    # fig.savefig(img_path)
    plt.savefig(img_path, bbox_inches='tight')
    plt.close()  # Close the plot to free up memory
    print(f"Shap Force Plot Image saved to {img_path}")
    return


def summary_plot(
        shap_values,
        data_to_explain=None,
        folder_path=IMAGE_FOLDER_PATH,
        # show_img=True,
        time_stamp=DEFAULT_TIME_STAMP,
        feature_names=None,
        max_display=-1
):
    """
    Plot the shap values for the model.

    :param shap_values: The shap values for the model.
    :param data_to_explain: The data to explain.
    :param folder_path: The folder path to save the image.
    :param show_img: Whether to show the image.
    :param time_stamp: The timestamp to use in the save path.
    :param feature_names: The feature names.
    :param max_display: The maximum number of features to display.
    :return: None
    """
    num_features = shap_values.shape[1]
    # Manually set the feature names
    shap_values.feature_names = feature_names
    # Set up Matplotlib figure
    plt.figure()
    # Set show=False to prevent immediate display
    shap_values_tmp = shap_values
    if len(shap_values_tmp.shape) == 3:
        shap_values_tmp = shap_values[:, :, 0]
    shap.plots.beeswarm(shap_values_tmp, show=False, max_display=max_display)
    plt.title("Num Features: " + str(num_features))
    plt.tight_layout()

    # Save the plot
    # Adjust path and format as needed
    img_path = os.path.join(
        folder_path, f'beeswarm_plot_{time_stamp}_num_fe_{num_features}.png')
    plt.savefig(img_path, bbox_inches='tight')
    print(f"Shap Beeswarm Plot Image saved to {img_path}")
    plt.close()  # Close the plot to free up memory
    return
