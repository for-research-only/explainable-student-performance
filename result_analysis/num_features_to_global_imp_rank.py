import argparse
import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from config import FEATURE_LIST


def process_dataframe_to_k(df: pd.DataFrame, k: int, feature_names: list = FEATURE_LIST) -> pd.DataFrame:
    """
    Processes the DataFrame by:

    1. Selecting the first k feature names from the provided list as the valid feature subset.
    2. Extracting rows starting from the row where the "Number of Features" column equals k until the end.
    3. Iterating over the feature columns (assumed to be named "1", "2", ... up to the last column):
       - For each cell, if the content is not in the valid feature subset, it is removed (set to NaN).
       - Then for each row, the non-NaN values are shifted leftward (preserving the order) so that no blank cells
         remain between valid values.
    4. Filtering the processed data to retain only the leftmost k columns.

    Parameters:
      df (pd.DataFrame): The input DataFrame.
      k (int): The number of features to select.
      feature_names (list): A list of feature names.

    Returns:
      pd.DataFrame: The processed DataFrame with exactly k feature columns.
    """
    # Validate inputs.
    if not isinstance(df, pd.DataFrame):
        raise ValueError("df must be a pandas DataFrame")
    if not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    if not isinstance(feature_names, list) or len(feature_names) < k:
        raise ValueError(
            "feature_names must be a list with at least k elements")

    # Step 1: Select the valid feature subset (first k features).
    valid_features = set(feature_names[:k])

    # Step 2: Extract rows starting from the row where "Number of Features" equals k.
    if "Number of Features" not in df.columns:
        raise ValueError(
            "DataFrame must contain a 'Number of Features' column")

    matching_rows = df[df["Number of Features"] == k]
    if matching_rows.empty:
        raise ValueError(f"No row with 'Number of Features' equal to {k}")

    start_index = matching_rows.index[0]
    df_extracted = df.loc[start_index:].copy()

    # Identify feature columns.
    # Here we assume the feature columns are named "1", "2", ... and exclude "Number of Features".
    feature_cols = [col for col in df_extracted.columns if str.isnumeric(col)]

    feature_cols = list()
    first_col_index = -1
    for i, col in enumerate(df_extracted.columns):
        if str.isnumeric(col):
            feature_cols.append(col)
            if first_col_index < 0:
                first_col_index = i

    # Step 3: For each column, remove any cell not in the valid feature subset.
    for col in feature_cols:
        df_extracted[col] = df_extracted[col].apply(
            lambda x: x if x in valid_features else np.nan)

    # Now, for each row, shift the non-NaN values to the left, preserving their order.
    def shift_row(row):
        # Get the non-NaN values (preserving original order).
        non_null_vals = [val for val in row if pd.notna(val)]
        # Pad the row with NaN so that its length remains the same.
        padded = non_null_vals + [np.nan] * (len(row) - len(non_null_vals))
        return pd.Series(padded, index=row.index)

    df_extracted[feature_cols] = df_extracted[feature_cols].apply(
        shift_row, axis=1)

    # Step 4: Retain only the leftmost k columns.
    result = df_extracted[df_extracted.columns[:first_col_index + k]].copy()
    out_df = result[df_extracted.columns[:first_col_index]].copy()

    # Initialize one column per feature with NaN.
    for feature in FEATURE_LIST[:k]:
        out_df[feature] = np.nan

    out_df.index = result.index
    n_features = k
    for idx, row in result.iterrows():
        for rank in range(1, n_features + 1):
            col_name = str(rank)
            if col_name in df.columns:
                feature = row[col_name]
                if feature in FEATURE_LIST:
                    out_df.loc[out_df.index == idx, feature] = rank

    return out_df, result


def statistic_and_plot(base_folder, out_df, output_file, flag_for_shap, output_suffix=''):
    output_suffix_title = '' if output_suffix is None or len(
        output_suffix.strip()) == 0 else output_suffix.strip().capitalize()
    output_suffix = '' if output_suffix is None or len(
        output_suffix.strip()) == 0 else "_" + output_suffix.strip().replace(" ", "_")

    # Save the processed DataFrame to a new CSV file.
    out_df.to_csv(output_file, index=False)

    df_new = out_df.copy().drop(out_df.columns[0], axis=1)
    # Compute mean, median, mode, and standard deviation
    mean_ranks = df_new.mean()
    median_ranks = df_new.median()
    mode_ranks = df_new.mode().iloc[0]
    std_ranks = df_new.std()
    # Create a summary dataframe
    feature_indices = np.arange(1, df_new.shape[1] + 1)
    feature_names = FEATURE_LIST[: df_new.shape[1]]
    rank_summary = pd.DataFrame({
        'Feature Index': feature_indices,
        'Feature Name': feature_names,
        'Mean Rank': mean_ranks,
        'Median Rank': median_ranks,
        'Mode Rank': mode_ranks,
        'Rank Standard Deviation': std_ranks
    }).sort_values(by='Median Rank')
    print(rank_summary)

    # Save the processed DataFrame to a new CSV file.
    summary_folder_path = base_folder
    os.makedirs(summary_folder_path, exist_ok=True)
    method_name = "SHAP" if flag_for_shap else "Counterfactual"
    summary_path = os.path.join(
        summary_folder_path, f"rank_summary_global_{method_name}{output_suffix}.csv")
    rank_summary.to_csv(summary_path, index=True)

    # Plot summary with plotly
    fig = px.bar(rank_summary, x=rank_summary.index, y='Median Rank',
                 title=f'Median of Feature Ranks Based on Global Feature Importance {output_suffix_title} ({method_name})')
    fig.show(config={"toImageButtonOptions": {"format": "svg"}})
    fig.write_html(
        f"images/median_rank_global_{method_name}{output_suffix}.html")

    # Likewise, sort by standard deviation, plot and save
    rank_summary = rank_summary.sort_values(by='Rank Standard Deviation')
    fig = px.bar(rank_summary, x=rank_summary.index, y='Rank Standard Deviation',
                 title=f'Standard Deviation of Feature Ranks Based on Global Feature Importance {output_suffix_title} ({method_name})')
    fig.show(config={"toImageButtonOptions": {"format": "svg"}})
    fig.write_html(f"images/std_rank_global_{method_name}{output_suffix}.html")

    print("Processed data saved to", output_file)

    # Plot a figure Rank Std. vs. Median Rank
    title = f"Scatter Plot of Rank Standard Deviation and Median Rank<br>Based on Global Feature Importance {output_suffix_title} ({method_name})"
    fig = px.scatter(
        rank_summary, x='Rank Standard Deviation',
        y='Median Rank',
        # text='Feature Index'
    )
    # fig.update_traces(textposition='top center')
    fig.update_layout(
        title={
            'text': title,
            'x': 0.5,
            'xanchor': 'center'},
        xaxis=dict(range=[0, 6]),
        yaxis=dict(range=[0, len(feature_indices)])
    )
    # A mapping from index to feature name
    feature_mapping = {k: v for k, v in zip(feature_indices, feature_names)}
    # Create a list of annotation dictionaries
    annotations = []
    for idx, feature in feature_mapping.items():
        row = rank_summary.loc[rank_summary['Feature Index'] == idx]
        x = row["Rank Standard Deviation"].values[0]
        y = row["Median Rank"].values[0]
        if feature == 'Final':
            continue  # Skip the 'Final' feature
        annotations.append(dict(
            # x-coordinate from the DataFrame
            x=x,
            y=y,  # y-coordinate from the DataFrame
            xref="x",
            yref="y",
            text=feature,  # Annotation text
            showarrow=True,  # Optionally, display an arrow
            arrowhead=1,
            ax=20,  # x-offset for the arrow
            ay=-20,  # y-offset for the arrow
            font=dict(
                size=22,
                color="black"
            ),
        ))
        # Add a pair of intersecting dashed lines at Midterm
        if feature == 'Midterm':
            # Add vertical dashed line
            fig.add_shape(
                type="line",
                x0=x, x1=x, y0=0, y1=40,
                xref='x', yref='y',
                line=dict(dash='dash', color='red'),
                layer='below',
                opacity=0.7
            )

            # Add horizontal dashed line
            fig.add_shape(
                type="line",
                x0=0, x1=6, y0=y, y1=y,
                xref='x', yref='y',
                line=dict(dash='dash', color='red'),
                layer='below',
                opacity=0.7
            )

            # Add a star marker
            fig.add_trace(go.Scatter(
                x=[x], y=[y],
                mode="markers",
                marker=dict(
                    symbol="star",
                    size=18,
                    color="green",
                    line=dict(width=2, color="green")
                ), name=feature))

    fig.update_layout(
        title_font=dict(size=28),  # Font size for the title
        xaxis=dict(title_font=dict(size=28), tickfont=dict(
            size=26)),  # X-axis labels and tick font size
        yaxis=dict(title_font=dict(size=28), tickfont=dict(
            size=26)),  # Y-axis labels and tick font size
        legend_title=dict(text='Legend', font=dict(
            size=26)),  # Legend title font size
        legend=dict(font=dict(size=26), orientation='h',
                    yanchor='bottom', xanchor='center', y=0.002, x=0.5, ),
    )
    fig.update_layout(annotations=annotations)
    fig.show(config={"toImageButtonOptions": {"format": "svg"}})
    fig.write_html(
        f"images/scatter_median_rank_and_std_global_{method_name}{output_suffix}.html")


def main(timestamp_default, flag_for_shap, consider_first_k=-1):
    # Default base folder path.
    if flag_for_shap:
        default_base_folder = f"explanations/shap/{timestamp_default}/ranks/"
    else:
        default_base_folder = f"explanations/cf/{timestamp_default}/ranks/"

    if 'explanations' not in os.listdir('.'):
        default_base_folder = os.path.join('..', default_base_folder)
    else:
        default_base_folder = os.path.join('.', default_base_folder)

    # Optionally, a user can provide a base folder path. For example:
    user_base_folder = None  # Replace with a folder path if provided, e.g., "./my_data/"

    # If a user folder is provided and it doesn't already end with "ranks/", append "ranks/".
    if user_base_folder:
        if os.path.basename(os.path.normpath(user_base_folder)) != "ranks":
            base_folder = os.path.join(user_base_folder, "ranks")
        else:
            base_folder = user_base_folder
    else:
        base_folder = default_base_folder

    # Define file paths.
    if flag_for_shap:
        input_file = os.path.join(
            base_folder, "rank_order_feature_importance.csv")
    else:
        input_file = os.path.join(
            base_folder, "rank_order_global_importance.csv")
    output_file = os.path.join(
        base_folder, "num_features_to_feature_importance_rank.csv")

    if consider_first_k == -1:
        consider_first_k = len(FEATURE_LIST)
    # Read the input CSV into a DataFrame.
    df = pd.read_csv(input_file)

    # Prepare an output DataFrame with "Number of Features" and one column per feature.
    out_df = pd.DataFrame({"Number of Features": df["Number of Features"]})
    for feature in FEATURE_LIST:
        out_df[feature] = np.nan

    # Process each row: for each valid rank column (from "1" up to the number in "Number of Features"),
    # record the rank (i.e. the column index) for the corresponding feature in FEATURE_LIST.
    for idx, row in df.iterrows():
        n_features = int(row["Number of Features"])
        for rank in range(1, n_features + 1):
            col_name = str(rank)
            if col_name in df.columns:
                feature = row[col_name]
                if feature in FEATURE_LIST:
                    out_df.loc[idx, feature] = rank

    out_df_consider_first_k, _ = process_dataframe_to_k(df, consider_first_k)
    statistic_and_plot(base_folder, out_df, output_file=output_file,
                       flag_for_shap=flag_for_shap,)
    statistic_and_plot(base_folder, out_df_consider_first_k,
                       output_file=output_file,
                       flag_for_shap=flag_for_shap,
                       output_suffix=f"consider first {consider_first_k}")


if __name__ == "__main__":
    # No matter what value is set for consider_first_k,
    # the function will consider all features and then consider the first k features.
    consider_first_k = 21
    timestamp_default = "_2025_02_06_23_58_49.992344"

    parser = argparse.ArgumentParser(
        description="Process feature importance ranks and generate statistics and plots.")
    parser.add_argument(
        '--flag_for_shap', action='store_true',
        help='Set this flag to process SHAP feature importance ranks. If not set, it will process counterfactual ranks.')

    parser.add_argument(
        '--timestamp', type=str, default=timestamp_default,
        help='Timestamp for the folder containing the input CSV files and related JSON files.')
    parser.add_argument(
        '--consider_first_k', type=int, default=consider_first_k,
        help='Number of features to consider for the analysis. Default is 21, which is the number of features in the dataset.')
    args = parser.parse_args()
    timestamp_default = args.timestamp
    consider_first_k = args.consider_first_k

    main(timestamp_default, flag_for_shap=args.flag_for_shap,
         consider_first_k=consider_first_k)
