import os
import argparse
import pandas as pd
import plotly.graph_objects as go

# The list of all 42 features in chronological order (from earliest at the bottom to Final at the top).
FEATURE_LIST = [
    "Lab Exercise 1", "Homework 1", "Activity 2", "Lab Exercise 2", "Homework 2", "Activity 3",
    "Lab Exercise 3", "Homework 3", "Activity 4", "Lab Exercise 4", "Homework 4", "Activity 5",
    "Lab Exercise 5", "Homework 5", "Activity 6", "Lab Exercise 6", "Homework 6", "Activity 7",
    "Lab Exercise 7", "Homework 7", "Midterm", "Activity 8", "Lab Exercise 8", "Homework 8",
    "Activity 9", "Lab Exercise 9", "Homework 9", "Activity 10", "Lab Exercise 10", "Homework 10",
    "Activity 11", "Lab Exercise 11", "Homework 11", "Activity 12", "Lab Exercise 12", "Homework 12",
    "Activity 13", "Lab Exercise 13", "Homework 13", "Activity 14", "Homework 14", "Final"
]


def plot_feature_importance(csv_path, fig_title, html_out, k=5):
    """
    Reads the CSV file (rank_order_feature_importance.csv) that is expected to have columns:
       "Number of Features", "1", "2", ..., "k", etc.
    It then creates a Plotly figure with:
       - X-axis: "Number of Features" (numeric)
       - Y-axis: feature names (taken from the rank columns) displayed on a categorical axis
         with levels given by FEATURE_LIST.
    For each available rank column (from "1" up to k), a trace is added.
    The figure is displayed in a browser and saved as an HTML file.
    """
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    if df.empty:
        print(f"No data in {csv_path}.")
        return

    # Convert "Number of Features" to numeric.
    df["Number of Features"] = pd.to_numeric(
        df["Number of Features"], errors="coerce")

    fig = go.Figure()

    # Determine available rank columns (e.g. "1", "2", … up to k).
    available_ranks = []
    for i in range(1, k + 1):
        col_name = str(i)
        if col_name in df.columns:
            available_ranks.append(col_name)
        else:
            break

    # For each available rank column, add a trace.
    for col in available_ranks:
        x_vals = df["Number of Features"].tolist()
        y_vals = df[col].tolist()
        fig.add_trace(go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="lines+markers",
            name=f"Rank {col}"
        ))

    fig.update_layout(
        title=fig_title,
        xaxis_title="Number of Features",
        yaxis_title="Feature",
        yaxis=dict(
            type="category",
            categoryorder="array",
            categoryarray=FEATURE_LIST
        ),
        autosize=True
    )

    fig.update_layout(
        title_font=dict(size=28),  # Font size for the title
        xaxis_title='Number of Features (Prefix Length)',
        xaxis=dict(title_font=dict(size=28), tickfont=dict(
            size=26)),  # X-axis labels and tick font size
        yaxis=dict(title_font=dict(size=28), tickfont=dict(
            size=26)),  # Y-axis labels and tick font size
        legend_title=dict(text='Rank Curves', font=dict(
            size=26)),  # Legend title font size
        legend=dict(font=dict(size=26), orientation='h',
                    yanchor='bottom', xanchor='center', y=0.007, x=0.5, )
    )
    fig.update_traces(
        marker=dict(size=6),  # Marker size for the points
    )

    fig.show(renderer="browser", config={
             "toImageButtonOptions": {"format": "svg"}})
    fig.write_html(html_out)
    print(f"Saved plot to {html_out}")


def main(flag_for_shap, timestamp_default, top_k=5):
    default_path_shap = rf"explanations/shap/{timestamp_default}"
    default_path_cf = rf"explanations/cf/{timestamp_default}"

    if 'explanations' not in os.listdir('.'):
        default_path_shap = os.path.join('..', default_path_shap)
        default_path_cf = os.path.join('..', default_path_cf)
    else:
        default_path_shap = os.path.join('.', default_path_shap)
        default_path_cf = os.path.join('.', default_path_cf)

    if flag_for_shap:
        default_path = default_path_shap
        output_prefix = "plot_shap_feature_importance"
    else:
        default_path = default_path_cf
        output_prefix = "plot_cf_global_importance"

    # The default base folder for input can be given either as the full folder with "ranks" appended
    # or without. We ensure that "ranks" is appended.
    base_folder = default_path
    if not base_folder.endswith("ranks"):
        base_folder = os.path.join(base_folder, "ranks")

    feature_importance_folder = base_folder
    if flag_for_shap:
        csv_path = os.path.join(feature_importance_folder,
                                "rank_order_feature_importance.csv")
    else:
        csv_path = os.path.join(feature_importance_folder,
                                "rank_order_global_importance.csv")

    # Ensure the output folder "images/" exists.
    output_image_folder = "images"
    os.makedirs(output_image_folder, exist_ok=True)
    html_out = os.path.join(output_image_folder, f"{output_prefix}.html")

    method_name = "SHAP" if flag_for_shap else "Counterfactual"
    fig_title = f"Ranked by {method_name} Feature Importance (Top {args.k} Features)"
    plot_feature_importance(csv_path, fig_title, html_out, k=args.k)


if __name__ == "__main__":
    timestamp_default = "_2025_02_06_23_58_49.992344"

    parser = argparse.ArgumentParser(
        description="Plot SHAP or Counterfactual feature importance rank order figures using Plotly."
    )
    parser.add_argument(
        "--timestamp", type=str, default=timestamp_default,
        help="Timestamp to use for the output folder. If not provided, uses a default value."
    )
    parser.add_argument(
        "--k", type=int, default=3,
        help="Number of top features to keep (default: 3)."
    )
    parser.add_argument(
        "--flag_for_shap", action='store_true',
        help="If set, plots Counterfactual feature importance. Otherwise, plots SHAP feature importance."
    )

    args = parser.parse_args()
    flag_for_shap = args.flag_for_shap
    timestamp_default = args.timestamp
    main(flag_for_shap, timestamp_default, top_k=args.k)
