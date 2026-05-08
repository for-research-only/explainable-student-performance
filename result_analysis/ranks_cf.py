import os
import argparse

import numpy as np
import pandas as pd


def process_local_importance_file(input_path, k=-1):
    """
    Reads aggregated_local_importance.csv.
    Expected columns: "Number of Features", "Sample", and additional columns containing importance scores.
    For each row, it sorts all available importance score columns (ignoring NaNs) in descending order.
    The output row will have columns:
      "Number of Features", "Sample", "Ranks", "1", "2", ... "k"
    where "Ranks" is a comma‐separated string of all sorted feature names.
    """
    df = pd.read_csv(input_path)
    new_rows = []
    for idx, row in df.iterrows():
        num_features = np.int32(row["Number of Features"])
        sample = row["Sample"]
        # Consider all columns except "Number of Features" and "Sample"
        score_cols = [col for col in df.columns if col not in [
            "Number of Features", "Sample"]]
        # Build dictionary: feature -> score (ignoring NaNs)
        score_dict = {col: row[col]
                      for col in score_cols if pd.notnull(row[col])}
        # Sort features descending by score
        sorted_features = sorted(
            score_dict.keys(), key=lambda x: score_dict[x], reverse=True)
        new_row = {
            "Number of Features": num_features,
            "Sample": sample
        }
        flag_k_modified = False  # flag to indicate if k was modified
        if k == -1:
            k = num_features
            flag_k_modified = True

        for i in range(1, k + 1):
            new_row[str(i)] = sorted_features[i - 1] if i - \
                1 < len(sorted_features) else ""
        new_rows.append(new_row)
        if flag_k_modified:
            k = -1
    return pd.DataFrame(new_rows)


def process_global_importance_file(input_path, k=-1):
    """
    Reads aggregated_global_importance.csv.
    Expected columns: "Number of Features" and additional columns with importance scores.
    For each row, it sorts all available importance score columns (ignoring NaNs) in descending order.
    The output row will have columns:
      "Number of Features", "Ranks", "1", "2", ... "k"
    where "Ranks" is a comma‐separated string of all sorted feature names.
    """
    df = pd.read_csv(input_path)
    new_rows = []
    for idx, row in df.iterrows():
        num_features = np.int32(row["Number of Features"])
        # All columns except "Number of Features"
        score_cols = [col for col in df.columns if col != "Number of Features"]
        score_dict = {col: row[col]
                      for col in score_cols if pd.notnull(row[col])}
        sorted_features = sorted(
            score_dict.keys(), key=lambda x: score_dict[x], reverse=True)
        new_row = {
            "Number of Features": num_features
        }
        flag_k_modified = False  # flag to indicate if k was modified
        if k == -1:
            k = num_features
            flag_k_modified = True

        for i in range(1, k + 1):
            new_row[str(i)] = sorted_features[i - 1] if i - \
                1 < len(sorted_features) else ""
        new_rows.append(new_row)
        if flag_k_modified:
            k = -1
    return pd.DataFrame(new_rows)


def main(default_path, k):
    if 'explanations' not in os.listdir('.'):
        default_path = f"../explanations/cf/{timestamp_default}/output"
    else:
        default_path = fr"./explanations/cf/{timestamp_default}/output"

    # Ensure base_folder ends with "output". If not, append it.
    base_folder = default_path
    if os.path.basename(base_folder).lower() != "output":
        base_folder = os.path.join(base_folder, "output")

    # Input files: aggregated_local_importance.csv and aggregated_global_importance.csv
    local_file = os.path.join(base_folder, "aggregated_local_importance.csv")
    global_file = os.path.join(base_folder, "aggregated_global_importance.csv")

    if not os.path.exists(local_file):
        print(f"Local importance file not found: {local_file}")
        return
    if not os.path.exists(global_file):
        print(f"Global importance file not found: {global_file}")
        return

    # Process the local file.
    local_df = process_local_importance_file(local_file, k)
    # Process the global file.
    global_df = process_global_importance_file(global_file, k)

    # The output folder is "ranks" in the parent folder of base_folder.
    parent_folder = os.path.dirname(base_folder)
    output_folder = os.path.join(parent_folder, "ranks")
    os.makedirs(output_folder, exist_ok=True)

    local_output_path = os.path.join(
        output_folder, "rank_order_local_importance.csv")
    global_output_path = os.path.join(
        output_folder, "rank_order_global_importance.csv")

    local_df.to_csv(local_output_path, index=False)
    global_df.to_csv(global_output_path, index=False)

    print(f"Rank order local importance saved to {local_output_path}")
    print(f"Rank order global importance saved to {global_output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process aggregated local and global importance files and produce ranked CSVs."
    )
    parser.add_argument(
        "--timestamp", type=str, default='_2025_02_06_23_58_49.992344',
        help="Timestamp to use for the output folder. If not provided, uses a default value."
    )
    parser.add_argument(
        "--k", type=int, default=-1,
        help="Number of top features to keep (default: -1, which means all features)."
    )
    args = parser.parse_args()
    timestamp_default = args.timestamp
    k = args.k
    main(timestamp_default, k)
