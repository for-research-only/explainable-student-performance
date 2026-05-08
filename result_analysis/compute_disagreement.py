import argparse
import os
import numpy as np
from scipy.stats import kendalltau
import json
import re
from collections import defaultdict
import plotly.graph_objs as go
from plotly.offline import plot
import plotly.express as px
import pandas as pd
from config import FEATURE_LIST


def feature_agreement(top_a, top_b, k):
    """
    Compute Feature Agreement:
      FA = |top_a ∩ top_b| / k
    where top_a and top_b are lists of top-k features.
    """
    return len(set(top_a).intersection(set(top_b))) / k


def rank_agreement(top_a, top_b, full_ranks_a, full_ranks_b, k):
    """
    Compute Rank Agreement:
      RA = (number of features in top_a ∩ top_b that have the same rank in full_ranks_a and full_ranks_b) / k
    """
    common = set(top_a).intersection(set(top_b))
    count = sum(1 for feat in common if full_ranks_a.get(
        feat) == full_ranks_b.get(feat))
    return count / k


def rank_correlation(full_ranks_a, full_ranks_b, F, consider_first_k=-1):
    """
    Compute Rank Correlation (Kendall Tau) between two rank assignments,
    focusing on the overlapping features.
    F is the set (or list) of features to consider.
    Only features present in both full_ranks_a and full_ranks_b are used.
    If fewer than two overlapping features exist, returns None.
    """
    # Only consider features that appear in both rankings.
    overlapping_features = [
        feat for feat in F[:consider_first_k] if feat in full_ranks_a and feat in full_ranks_b]

    if len(overlapping_features) < 2:
        return None  # Not enough overlapping features to compute correlation.

    # Extract the corresponding ranks for the overlapping features.
    ranks_a = [full_ranks_a[feat] for feat in overlapping_features]
    ranks_b = [full_ranks_b[feat] for feat in overlapping_features]

    tau, _ = kendalltau(ranks_a, ranks_b, variant='b', method='auto')
    if np.isnan(tau):
        tau = 0  # Replace nan with zero.
    return tau


def compute_for_pair(
        importance_sequence_list,
        feature_list,
        # flag_for_shap,
        index_i=None,
        index_j=None,
        consider_first_k=-1
):
    feature_list = feature_list.copy()

    if index_i is None and index_j is None:
        assert len(
            importance_sequence_list) == 2, "Importance list should contain two sequences."
        index_i, index_j = 0, 1

    imp_seq_i, imp_seq_j = importance_sequence_list[index_i], importance_sequence_list[index_j]
    k, l = len(imp_seq_i), len(imp_seq_j)
    min_len, max_len = min(k, l), max(k, l)

    if consider_first_k > 0:
        assert consider_first_k <= len(
            feature_list), "Parameter consider_first_k should be less than or equal to the length of feature_list."
        # assert consider_first_k <= min_len, "Parameter consider_first_k should be less than or equal to the minimal length of the two sequences."
    elif consider_first_k == -1:
        consider_first_k = min_len
    else:
        raise RuntimeError(
            f"consider_first_k = {consider_first_k} is unexpected.")

    if consider_first_k > min_len:
        consider_first_k = min_len
    # Ensure the length of the sequences is the same for comparison.

    # Compute Ranking
    # Sort indices based on the absolute values in descending order
    def fn(i):
        return abs(imp_seq_i[i])

    imp_seq_i_abs_sorted_idx = sorted(
        range(len(imp_seq_i)), key=fn, reverse=True)

    def fn(i):
        return abs(imp_seq_j[i])

    imp_seq_j_abs_sorted_idx = sorted(
        range(len(imp_seq_j)), key=fn, reverse=True)

    # For display, convert the index sequnces into feature sequences.
    ranking_i_abs_sorted = [feature_list[i] for i in imp_seq_i_abs_sorted_idx]
    # ranking_i_abs_sorted_dict = {feature_list[i]: m for m, i in enumerate(imp_seq_i_abs_sorted_idx, 1)}
    ranking_j_abs_sorted = [feature_list[j] for j in imp_seq_j_abs_sorted_idx]
    # ranking_j_abs_sorted_dict = {feature_list[j]: m for m, j in enumerate(imp_seq_j_abs_sorted_idx, 1)}

    # For imp_seq_i
    df_i = pd.DataFrame({
        'feature': feature_list[: len(imp_seq_i)],
        'importance': [abs(val) for val in imp_seq_i]
    })
    df_i['rank'] = df_i['importance'].rank(method='dense', ascending=False)
    ranking_i_abs_sorted_dict = dict(zip(df_i['feature'], df_i['rank']))

    # For imp_seq_j
    df_j = pd.DataFrame({
        'feature': feature_list[: len(imp_seq_j)],
        'importance': [abs(val) for val in imp_seq_j]
    })
    df_j['rank'] = df_j['importance'].rank(method='dense', ascending=False)
    ranking_j_abs_sorted_dict = dict(zip(df_j['feature'], df_j['rank']))

    # Obtain the top-k features
    ranking_i_top_k = ranking_i_abs_sorted[:consider_first_k]
    ranking_j_top_k = ranking_j_abs_sorted[:consider_first_k]

    fa = feature_agreement(ranking_i_top_k,
                           ranking_j_top_k, consider_first_k)
    rc = rank_correlation(ranking_i_abs_sorted_dict,
                          ranking_j_abs_sorted_dict, feature_list, consider_first_k)
    ra_consider_top_k = rank_agreement(
        ranking_i_top_k,
        ranking_j_top_k,
        ranking_i_abs_sorted_dict,
        ranking_j_abs_sorted_dict, consider_first_k)  # Consider top k features
    return fa, rc, ra_consider_top_k


def collect_matching_files(directory):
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
    files_info = collect_matching_files(base_folder)
    fpath = None
    buffer = dict()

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
    return buffer


def ranking_comparing_given_num_features(base_folder, option_fixed_ranking=-1, filter=None, flag_for_shap=True, consider_first_k=-1):
    importance_data = get_importance_data(base_folder)
    fa_rc_ra_dict = defaultdict(dict)
    fa_rc_ra_with_last_dict = defaultdict(dict)

    if option_fixed_ranking in [-1, -2]:
        num_features = len(FEATURE_LIST)
        data1 = importance_data[num_features]
    elif option_fixed_ranking in [-3, -4]:  # The half of features
        num_features = len(FEATURE_LIST) // 2
        data1 = importance_data[num_features]
    else:
        raise ValueError("Unexpected value")

    # Use the global-level importance
    if option_fixed_ranking in [-2, -4]:
        if flag_for_shap:
            imp1_dict = data1['summary_importance'][0]  # Importance Dictionary
            # ranking in the order of the original features
            imp1 = [imp1_dict[k]
                    for k in FEATURE_LIST if k in imp1_dict.keys()]
        else:
            imp1_list = data1['summary_importance']
            imp1_dict = {k: v for k, v in zip(
                data1['feature_names'], imp1_list[:-1])}
            # ranking in the order of the original features
            imp1 = [imp1_dict[k]
                    for k in FEATURE_LIST if k in imp1_dict.keys()]

    for num_features in sorted(importance_data.keys()):
        feature_list1 = data1['feature_names']
        # the ranking related data to be compared with
        data2 = importance_data[num_features]
        feature_list2 = data2['feature_names']

        l1, l2 = len(feature_list1), len(feature_list2)
        # Use the full feature list to provide information, but compute with subsets or not is at the user's discretion
        feature_list = feature_list1 if l1 >= l2 else feature_list2

        if flag_for_shap:
            imp_list1 = data1['shap_list']  # Importance List
            imp_list2 = data2['shap_list']
            predictions = np.array(data2['predictions'], dtype=int)
        else:
            imp_list1 = data1['local_importance']
            imp_list2 = data2['local_importance']
            if 'predictions' not in data2.keys():
                predictions = np.array(np.array(data2['test_data']).squeeze()[
                    :, -1] >= 0.5, dtype=int)
            else:
                predictions = np.array(data2['predictions'], dtype=int)

        # For each observation i
        for index in range(np.shape(imp_list2)[0]):
            if option_fixed_ranking in [-1, -3]:
                # Use the last one which considers all features for each observation
                # ranking in the order of the original features
                imp1 = imp_list1[index]

            if flag_for_shap:
                if 'test_data' in data2.keys():
                    # Use the last one which considers all features for each observation
                    tru = int(data2['test_data'][index]['Pass/Fail'])
                else:
                    tru = int(data2['ground_truth'][index])
            else:
                tru = data2['ground_truth'][index]

            pred = predictions[index]
            # Apply data filter
            if filter is not None:
                filter_op = filter['filter_op']
                if 1 == filter_op and 1 != tru:  # Select cases with positive ground truth
                    continue
                elif -1 == filter_op and 0 != tru:  # Select cases with negative ground truth
                    continue
                # Select false negative cases
                elif -2 == filter_op and not (1 == tru and 0 == pred):
                    continue
                # Select false positive cases
                elif 2 == filter_op and not (0 == tru and 1 == pred):
                    continue
                # Select true negative cases
                elif -3 == filter_op and not (0 == tru and 0 == pred):
                    continue
                # Select true positive cases
                elif 3 == filter_op and not (1 == tru and 1 == pred):
                    continue
                elif -4 == filter_op and tru == pred:  # Select wrongly predicted cases
                    continue
                elif 4 == filter_op and tru != pred:  # Select correctly predicted cases
                    continue
            # Compute rank related metrics
            # rankings in the order of the original features
            imp_list_pair = [imp1, imp_list2[index]]

            res = compute_for_pair(
                imp_list_pair, feature_list=feature_list, consider_first_k=consider_first_k)
            fa_rc_ra_dict[num_features][index] = dict(
                Num_Features=num_features,
                Feature_Agreement=res[0],
                Rank_Correlation=res[1],
                Rank_Agreement=res[2],
                Ground_Truth=tru,
                Prediction=pred)

            if option_fixed_ranking in [-2, -4]:  # Directly reuse
                pass
            else:  # Compute by itself
                # Compute rank related metrics
                if flag_for_shap:
                    imp1_dict = data1['summary_importance'][0]
                    imp1 = [imp1_dict[k]
                            for k in FEATURE_LIST if k in imp1_dict.keys()]
                else:
                    imp1_list = data1['summary_importance']
                    imp1_dict = {k: v for k, v in zip(
                        data1['feature_names'], imp1_list[:-1])}
                    # ranking in the order of the original features
                    imp1 = [imp1_dict[k]
                            for k in FEATURE_LIST if k in imp1_dict.keys()]
                imp_list_pair = [imp1, imp_list2[index]]
                res = compute_for_pair(
                    imp_list_pair, feature_list=feature_list)

            fa_rc_ra_with_last_dict[num_features][index] = dict(
                Num_Features=num_features,
                Feature_Agreement=res[0],
                Rank_Correlation=res[1],
                Rank_Agreement=res[2],
                Ground_Truth=tru, Prediction=pred)
            print(res)

    return fa_rc_ra_dict, fa_rc_ra_with_last_dict


# Function to create a fill trace (shaded area for ±1 std)
def create_fill_trace(x, mean, std, fillcolor, name):
    # Build x values for the fill trace by concatenating the x-axis and its reverse
    x_fill = x + x[::-1]
    # Compute the upper and lower boundaries
    upper = [m + s for m, s in zip(mean, std)]
    lower = [m - s for m, s in zip(mean, std)]
    y_fill = upper + lower[::-1]

    return go.Scatter(
        x=x_fill,
        y=y_fill,
        fill='toself',
        fillcolor=fillcolor,
        line=dict(color='rgba(255,255,255,0)'),
        showlegend=False,
        name=name
    )


def plot_fa_rc_ra(fa_rc_ra_dict, fa_rc_ra_with_last_dict, filename):
    # Ensure the output directory exists
    os.makedirs("./images", exist_ok=True)

    # Sort the feature counts (first-level keys)
    features = sorted(fa_rc_ra_dict.keys())

    # Prepare lists for averages and standard deviations
    mean_fa, std_fa = [], []
    mean_rc, std_rc = [], []
    mean_ra, std_ra = [], []

    # Loop through each feature count and compute metrics
    for feat in features:
        # fa_rc_ra_dict[feat] is a dictionary mapping instance_index -> record
        # Each record is assumed to be a dictionary with keys 'fa', 'rc', 'ra'
        values = list(fa_rc_ra_dict[feat].values())
        fa_vals = [v['Feature_Agreement'] for v in values]
        rc_vals = [v['Rank_Correlation'] for v in values]
        ra_vals = [v['Rank_Agreement'] for v in values]

        mean_fa.append(np.mean(fa_vals))
        std_fa.append(np.std(fa_vals))

        mean_rc.append(np.mean(rc_vals))
        std_rc.append(np.std(rc_vals))

        mean_ra.append(np.mean(ra_vals))
        std_ra.append(np.std(ra_vals))

    # Create traces for FA
    trace_fa_fill = create_fill_trace(
        features, mean_fa, std_fa, 'rgba(255, 0, 0, 0.2)', 'FA ± std')
    trace_fa_mean = go.Scatter(
        x=features,
        y=mean_fa,
        mode='lines+markers',
        line=dict(color='red'),
        name='FA'
    )

    # Create traces for RC
    trace_rc_fill = create_fill_trace(
        features, mean_rc, std_rc, 'rgba(0, 255, 0, 0.2)', 'RC ± std')
    trace_rc_mean = go.Scatter(
        x=features,
        y=mean_rc,
        mode='lines+markers',
        line=dict(color='green'),
        name='RC'
    )

    # Create traces for RA
    trace_ra_fill = create_fill_trace(
        features, mean_ra, std_ra, 'rgba(0, 0, 255, 0.2)', 'RA ± std')
    trace_ra_mean = go.Scatter(
        x=features,
        y=mean_ra,
        mode='lines+markers',
        line=dict(color='blue'),
        name='RA'
    )

    # Combine all traces in a single figure
    fig = go.Figure(data=[
        trace_fa_fill, trace_fa_mean,
        trace_rc_fill, trace_rc_mean,
        trace_ra_fill, trace_ra_mean
    ])

    # Update layout details
    fig.update_layout(
        title={
            'text': "Average FA, RC, and RA vs Number of Features (±1 Std Dev)",
            'x': 0.5,
            'xanchor': 'center'
        },
        xaxis_title="Number of Features (Prefix Length)",
        yaxis_title="Metric Value",
        yaxis=dict(range=(-0.3, 1.05), title_font=dict(size=28),
                   tickfont=dict(size=26)),
        xaxis=dict(range=(5, len(FEATURE_LIST) + 1),
                   title_font=dict(size=28), tickfont=dict(size=26)),
        title_font=dict(size=28),  # Font size for the title
        legend_title=dict(text='Metrics', font=dict(
            size=26)),  # Legend title font size
        legend=dict(font=dict(size=26), orientation='h',
                    yanchor='bottom', xanchor='center', y=0.002, x=0.5, ),
    )

    if filename is not None:
        plot(fig, filename=filename, auto_open=True, config={
            "toImageButtonOptions": {"format": "svg"}})

    if fa_rc_ra_with_last_dict is None:
        return
    scatter_plot(fa_rc_ra_with_last_dict)
    return


def plot_fa_rc_ra_separate(k_to_fa_rc_ra_dict, filename=None):
    # Ensure the output directory exists
    os.makedirs("./images", exist_ok=True)
    k_to_mean_std_fa = dict()
    k_to_mean_std_rc = dict()
    k_to_mean_std_ra = dict()

    for consider_first_k, fa_rc_ra_dict in k_to_fa_rc_ra_dict.items():
        # Sort the feature counts (first-level keys)
        features = sorted(fa_rc_ra_dict.keys())

        # Prepare lists for averages and standard deviations
        mean_fa, std_fa = [], []
        mean_rc, std_rc = [], []
        mean_ra, std_ra = [], []

        # Loop through each feature count and compute metrics
        for feat in features:
            # fa_rc_ra_dict[feat] is a dictionary mapping instance_index -> record
            # Each record is assumed to be a dictionary with keys 'fa', 'rc', 'ra'
            values = list(fa_rc_ra_dict[feat].values())
            fa_vals = [v['Feature_Agreement'] for v in values]
            rc_vals = [v['Rank_Correlation'] for v in values]
            ra_vals = [v['Rank_Agreement'] for v in values]

            mean_fa.append(np.mean(fa_vals))
            std_fa.append(np.std(fa_vals))

            mean_rc.append(np.mean(rc_vals))
            std_rc.append(np.std(rc_vals))

            mean_ra.append(np.mean(ra_vals))
            std_ra.append(np.std(ra_vals))

        k_to_mean_std_fa[consider_first_k] = (mean_fa, std_fa)
        k_to_mean_std_rc[consider_first_k] = (mean_rc, std_rc)
        k_to_mean_std_ra[consider_first_k] = (mean_ra, std_ra)

    metric_name_to_mean_std_traces = defaultdict(list)
    configs = [
        {'color': 'red', 'name': 'FA', 'data': k_to_mean_std_fa},
        {'color': 'green', 'name': 'RC', 'data': k_to_mean_std_rc},
        {'color': 'blue', 'name': 'RA', 'data': k_to_mean_std_ra}
    ]

    for config in configs:
        k_to_mean_std = config['data']
        for consider_first_k, (mean_m, std_m) in k_to_mean_std.items():
            # Create traces for FA
            # trace_fa_fill = create_fill_trace(
            #     features, mean_m, std_m, 'rgba(255, 0, 0, 0.2)', f'{config["name"]}_{consider_first_k} ± std')
            trace_fa_mean = go.Scatter(
                x=features,
                y=mean_m,
                mode='lines+markers',
                # line=dict(color=config['color']),
                marker=dict(size=10, symbol='circle'),
                name=f"{config['name']}_{consider_first_k}"
            )
            # metric_name_to_mean_std_traces[config['name']].extend(
            #     [trace_fa_fill, trace_fa_mean])
            metric_name_to_mean_std_traces[config['name']].extend(
                [trace_fa_mean])

        fig = go.Figure(data=metric_name_to_mean_std_traces[config['name']])

        # Update layout details
        fig.update_layout(
            title={
                'text': "Average FA, RC, or RA vs Number of Features (±1 Std Dev)",
                'x': 0.5,
                'xanchor': 'center'
            },
            xaxis_title="Number of Features (Prefix Length)",
            yaxis_title="Metric Value",
            yaxis=dict(range=(0.0, 1.05), title_font=dict(size=28),
                       tickfont=dict(size=26)),
            xaxis=dict(range=(5, len(FEATURE_LIST) + 1),
                       title_font=dict(size=28), tickfont=dict(size=26)),
            title_font=dict(size=28),  # Font size for the title
            legend_title=dict(text='Metrics', font=dict(
                size=20)),  # Legend title font size
            legend=dict(font=dict(size=20), orientation='h',
                        yanchor='bottom', xanchor='center', y=-0.002, x=0.5, ),
        )
        # Show the plot
        fig.show(config={"toImageButtonOptions": {"format": "svg"}})

    return


def compare3(base_folder):
    # filter = {'filter_op': -4}
    filter = None

    consider_first_k_list = [5, 10, 15, 20, 25, 30]
    k_to_fa_rc_ra_dict = dict()
    for consider_first_k in consider_first_k_list:
        fa_rc_ra_dict, _ = ranking_comparing_given_num_features(
            base_folder, filter=filter, flag_for_shap=flag_for_shap, consider_first_k=consider_first_k)
        k_to_fa_rc_ra_dict[consider_first_k] = fa_rc_ra_dict

    plot_fa_rc_ra_separate(k_to_fa_rc_ra_dict)


def compare(timestamp_default):
    # filter = {'filter_op': -4}
    filter = None
    # Default base folder path.
    if 'explanations' not in os.listdir('.'):
        default_base_folder1 = f"../explanations/shap/{timestamp_default}/"
        default_base_folder2 = f"../explanations/cf/{timestamp_default}/"
    else:
        default_base_folder1 = f"explanations/shap/{timestamp_default}/"
        default_base_folder2 = f"explanations/cf/{timestamp_default}/"

    importance_data1 = get_importance_data(default_base_folder1)
    importance_data2 = get_importance_data(default_base_folder2)
    fa_rc_ra_dict = defaultdict(dict)

    for num_features in sorted(importance_data1.keys()):
        data1 = importance_data1[num_features]
        feature_list1 = data1['feature_names']
        # the ranking-related data to be compared with
        data2 = importance_data2[num_features]
        feature_list2 = data2['feature_names']

        l1, l2 = len(feature_list1), len(feature_list2)
        # Use the full feature list to provide information, but compute with subsets or not is at the user's discretion
        feature_list = feature_list1 if l1 >= l2 else feature_list2

        imp_list1 = data1['shap_list']  # Importance List
        predictions = np.array(data1['predictions'], dtype=int)
        imp_list2 = data2['local_importance']

        if 'ground_truth' in data2.keys():
            true_labels = data2['ground_truth']
        else:
            true_labels = data1['ground_truth']

        # For each observation i
        for index in range(np.shape(imp_list2)[0]):
            # tru = int(data1['test_data'][index]['Pass/Fail'])
            tru = true_labels[index]

            pred = predictions[index]
            # Apply data filter
            if filter is not None:
                filter_op = filter['filter_op']
                if 1 == filter_op and 1 != tru:  # Select cases with positive ground truth
                    continue
                elif -1 == filter_op and 0 != tru:  # Select cases with negative ground truth
                    continue
                # Select false negative cases
                elif -2 == filter_op and not (1 == tru and 0 == pred):
                    continue
                # Select false positive cases
                elif 2 == filter_op and not (0 == tru and 1 == pred):
                    continue
                # Select true negative cases
                elif -3 == filter_op and not (0 == tru and 0 == pred):
                    continue
                # Select true positive cases
                elif 3 == filter_op and not (1 == tru and 1 == pred):
                    continue
                elif -4 == filter_op and tru == pred:  # Select wrongly predicted cases
                    continue
                elif 4 == filter_op and tru != pred:  # Select correctly predicted cases
                    continue

            # Compute rank related metrics
            # rankings in the order of the original features
            imp_list_pair = [imp_list1[index], imp_list2[index]]

            res = compute_for_pair(imp_list_pair, feature_list=feature_list)
            fa_rc_ra_dict[num_features][index] = dict(
                Num_Features=num_features, Feature_Agreement=res[0],
                Rank_Correlation=res[1], Rank_Agreement=res[2],
                Ground_Truth=tru, Prediction=pred)
            print(res)

    plot_fa_rc_ra(fa_rc_ra_dict, None,
                  filename='./images/fa_rc_ra_compare.html')


def main(timestamp_default, flag_for_shap, flag_for_cross_compare=False, flag_for_intra_compare=False):
    if flag_for_cross_compare:
        # If flag_for_compare is True, compare SHAP and CF explanations.
        compare(timestamp_default)
        return

    # Default base folder path.
    if flag_for_shap:
        default_base_folder = f"explanations/shap/{timestamp_default}/"
    else:
        default_base_folder = f"explanations/cf/{timestamp_default}/"

    if 'explanations' not in os.listdir('.'):
        default_base_folder = os.path.join('..', default_base_folder)
    else:
        default_base_folder = os.path.join('.', default_base_folder)

    base_folder = default_base_folder
    # Define output folder for individual sample files.

    if flag_for_intra_compare:
        # If flag_for_intra_compare is True, compare explanations of individual samples with the single explanation method.
        compare3(base_folder)
        return

    output_folder = os.path.join(
        base_folder, "num_features_to_feature_rank_individuals")
    os.makedirs(output_folder, exist_ok=True)

    # filter = {'filter_op': -4}
    filter = None
    fa_rc_ra_dict, fa_rc_ra_with_last_dict = ranking_comparing_given_num_features(
        base_folder, filter=filter, flag_for_shap=flag_for_shap)

    # Save the interactive plot as an HTML file
    if flag_for_shap:
        filename = './images/fa_rc_ra_shap.html'
    else:
        filename = './images/fa_rc_ra_cf.html'
    plot_fa_rc_ra(fa_rc_ra_dict, fa_rc_ra_with_last_dict, filename=filename)


def scatter_plot(fa_rc_ra_with_last_dict, plot=True):
    # Scattering plot of FA and RC
    # RA(ranking1, ranking2) and RC(ranking1, ranking2)
    # ranking1: the global-level importance ranking
    # ranking2: the individual-level importance ranking
    title = f"Scatter Plot of Rank Agreement and Rank Correlation<br>Individual-Level vs. Global-Level Importance Ranking"
    fa_rc_ra_with_last_pd = pd.DataFrame.from_dict(
        fa_rc_ra_with_last_dict[len(FEATURE_LIST)]).transpose()
    fa_rc_ra_with_last_pd['Ground_Truth'] = fa_rc_ra_with_last_pd['Ground_Truth'].replace({
        1.0: 'Pass', 0.0: 'Fail'})
    fa_rc_ra_with_last_pd['Prediction'] = fa_rc_ra_with_last_pd['Prediction'].replace({
        1.0: 'Pass', 0.0: 'Fail'})
    # Define the conditions
    conditions = [
        (fa_rc_ra_with_last_pd['Ground_Truth'] == 'Pass') & (
            fa_rc_ra_with_last_pd['Prediction'] == 'Pass'),
        (fa_rc_ra_with_last_pd['Ground_Truth'] == 'Fail') & (
            fa_rc_ra_with_last_pd['Prediction'] == 'Fail'),
        (fa_rc_ra_with_last_pd['Ground_Truth'] == 'Fail') & (
            fa_rc_ra_with_last_pd['Prediction'] == 'Pass'),
        (fa_rc_ra_with_last_pd['Ground_Truth'] == 'Pass') & (
            fa_rc_ra_with_last_pd['Prediction'] == 'Fail')
    ]

    # Define corresponding outcomes: True Positive, True Negative, False Positive, False Negative
    choices = ['TP', 'TN', 'FP', 'FN']

    # Create the new column "Outcome"
    fa_rc_ra_with_last_pd['Outcome'] = np.select(
        conditions, choices, default='Unknown')
    # Additional computation
    # Count the occurrences of each outcome
    outcome_counts = fa_rc_ra_with_last_pd['Outcome'].value_counts()

    TP = outcome_counts.get('TP', 0)
    TN = outcome_counts.get('TN', 0)
    FP = outcome_counts.get('FP', 0)
    FN = outcome_counts.get('FN', 0)

    # Total number of samples
    total = TP + TN + FP + FN

    # Calculate metrics
    accuracy = (TP + TN) / total if total > 0 else np.nan
    precision = TP / (TP + FP) if (TP + FP) > 0 else np.nan
    recall = TP / (TP + FN) if (TP + FN) > 0 else np.nan
    f1_score = 2 * (precision * recall) / (precision +
                                           recall) if (precision + recall) > 0 else np.nan

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1_score)
    size_map = {
        'TP': 1,
        'TN': 1,
        'FP': 3,
        'FN': 3,
    }
    fa_rc_ra_with_last_pd['size'] = fa_rc_ra_with_last_pd['Outcome'].map(
        size_map)  # Map marker sizes based on 'Outcome'
    if plot:
        # Create the scatter plot
        scatter_plot_helper(fa_rc_ra_with_last_pd, title=title)
    return fa_rc_ra_with_last_pd


def scatter_plot_helper(
    fa_rc_ra_with_last_pd, title,
    xy_name_dict=None, xy_name_label_dict=None,
    range_x=[-1, 1], range_y=[-1, 1]
):
    if xy_name_label_dict is None:
        xy_name_dict = {
            'y_col_name': 'Rank_Agreement',
            'x_col_name': 'Rank_Correlation'
        }
        xy_name_label_dict = {
            'Rank_Agreement': 'Rank Agreement',
            'Rank_Correlation': 'Rank Correlation'
        }
    # Create the scatter plot
    fig = px.scatter(
        fa_rc_ra_with_last_pd,
        y=xy_name_dict['y_col_name'],
        x=xy_name_dict['x_col_name'],
        # color='Ground_Truth',
        # color='Prediction',
        color='Outcome',
        symbol='Outcome',
        size='size',  # Map marker sizes based on 'Outcome'
        color_discrete_sequence=["blue", "red", "green", "cyan"],
        labels=xy_name_label_dict,
        range_x=range_x,
        range_y=range_y,
    )
    # fig.update_traces(marker=dict(size=12))
    # fig.add_shape(
    #     type='line',
    #     x0=min(range_x),  # Start of line in x-axis
    #     y0=min(range_x),  # Start of line in y-axis
    #     x1=max(range_x),  # End of line in x-axis
    #     y1=max(range_x),  # End of line in y-axis
    #     line=dict(color='black', dash='dash'),  # Dashed black line
    #     name="Reference Line (y = x)"  # Legend entry for the line
    # )

    fig.update_layout(
        title={
            'text': title,
            'x': 0.5,
            'xanchor': 'center'},
        title_font=dict(size=28),  # Font size for the title
        # X-axis labels and tick font size
        xaxis=dict(range=[-1, 1], title_font=dict(size=28),
                   tickfont=dict(size=26)),
        # Y-axis labels and tick font size
        yaxis=dict(range=[-1, 1], title_font=dict(size=28),
                   tickfont=dict(size=26)),
        legend_title=dict(text='Categories', font=dict(
            size=26)),  # Legend title font size
        legend=dict(font=dict(size=26), orientation='h',
                    yanchor='bottom', xanchor='center', y=0.01, x=0.5, ),
    )
    fig.show(config={"toImageButtonOptions": {"format": "svg"}})
    return


if __name__ == "__main__":
    timestamp_default = '_2025_02_06_23_58_49.992344'
    parser = argparse.ArgumentParser(
        description="Compute and plot feature agreement, rank correlation, and rank agreement."
    )
    parser.add_argument(
        "--timestamp", type=str, default=timestamp_default, required=False,
        help="Timestamp to use for the output folder. If not provided, uses a default value _2025_02_06_23_58_49.992344."
    )
    parser.add_argument(
        "--flag_for_shap", action='store_true', required=False,
        help="Flag to indicate whether to use SHAP explanations (default: False for Counterfactual)."
    )
    parser.add_argument(
        "--flag_for_cross_compare", action='store_true', required=False,
        help="Flag to indicate whether to compare SHAP and CF explanations."
    )
    parser.add_argument(
        "--flag_for_intra_compare", action='store_true', required=False,
        help="Flag to indicate whether to compare explanations of individual samples with the single explanation method."
    )
    args = parser.parse_args()
    timestamp_default = args.timestamp
    if not timestamp_default.startswith('_'):
        timestamp_default = '_' + timestamp_default
    flag_for_shap = args.flag_for_shap
    assert not (args.flag_for_cross_compare and args.flag_for_intra_compare), \
        "Cannot set both flag_for_cross_compare and flag_for_intra_compare to True."
    main(timestamp_default, flag_for_shap,
         flag_for_cross_compare=args.flag_for_cross_compare,
         flag_for_intra_compare=args.flag_for_intra_compare)
