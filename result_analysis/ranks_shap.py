import os
import re
import argparse
import pandas as pd
import io


def process_feature_importance(input_file, k=-1):
    """
    Processes the Feature_Importance.csv file. The file structure is assumed as:
      - First line: "Special Block: Feature Importance"
      - Then, for each instance, a blank line and a marker line like:
           --- Instance [D] ---
      - Immediately following the marker is a CSV representation of a dataframe.

    For each dataframe, extract the first row – this row is expected to have its second column equal to "Feature".
    Then create a record as follows:
      * The first output field is the "Number of Features" (from the first column of that row).
      * Then, for the remaining columns, skip the second column ("Feature") and take the first k feature names.

    Returns:
      A list of records (each record is a dict) with keys:
        "Number of Features", "1", "2", ... "k"
    """
    records = []

    with open(input_file, 'r') as f:
        lines = f.readlines()

    # Skip the first line ("Special Block: Feature Importance")
    lines = lines[1:]

    instance_pattern = re.compile(r"^--- Instance (\d+) ---")
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line == "":  # skip blank lines
            i += 1
            continue

        # Look for the marker line
        m = instance_pattern.match(line)
        if m:
            # We found an instance marker.
            # Optionally, we could record the instance number as m.group(1)
            # Now, advance to the next non-blank line, which starts the CSV text for the dataframe.
            i += 1
            # Collect CSV lines until we hit a marker or end of file.
            csv_lines = []
            while i < len(lines) and not instance_pattern.match(lines[i].strip()):
                # Stop if we encounter a line that is exactly blank and then a marker in the next iteration
                # (but here we simply collect all non-marker lines)
                csv_lines.append(lines[i])
                i += 1

            # Join the collected lines into a CSV string.
            csv_text = "".join(csv_lines).strip()
            if csv_text == "":
                continue
            try:
                # Read the CSV text into a dataframe.
                # We do not use any index_col here.
                df_instance = pd.read_csv(io.StringIO(csv_text))
            except Exception as e:
                print(f"Error reading instance dataframe: {e}")
                continue

            if df_instance.empty:
                continue

            # Extract the first row.
            first_row = df_instance.iloc[0]
            # We assume the first column is "Number of Features" (a number),
            # the second column is "index" whose value is "Feature".
            if str(first_row.iloc[1]).strip() != "Feature":
                print(
                    "Warning: Expected the second column value to be 'Feature'. Skipping instance.")
                continue

            # The output row: first field is the number from the first column.
            output_record = {"Number of Features": first_row.iloc[0]}
            # Then, from the remaining columns (starting at index 2), take the first k feature names.
            features = first_row.iloc[2:].tolist()
            flag_k_modified = False  # flag to indicate if k was modified
            if k == -1:
                k = len(features)
                flag_k_modified = True

            for j in range(1, k + 1):
                output_record[str(j)] = features[j - 1] if j - \
                    1 < len(features) else ""
            records.append(output_record)
            if flag_k_modified:
                k = -1
                # flag_k_modified = False
        else:
            # If the line does not match a marker, skip it.
            i += 1

    return records


def main(default_path, k):
    if 'explanations' not in os.listdir('.'):
        default_path = f"../explanations/shap/{timestamp_default}/output/"
    else:
        default_path = f"./explanations/shap/{timestamp_default}/output/"

    output_folder = os.path.dirname(os.path.abspath(default_path))
    base_folder = default_path

    # Input file is assumed to be in the base folder with name "Feature_Importance.csv"
    input_file = os.path.join(base_folder, "Feature_Importance.csv")
    if not os.path.exists(input_file):
        print(f"Input file {input_file} does not exist.")
        return

    records = process_feature_importance(input_file, k)
    if not records:
        print("No valid records processed.")
        return

    # Create a dataframe from each record and concatenate them.
    records_df = [pd.DataFrame([r]) for r in records]
    df_out = pd.concat(records_df, ignore_index=True)

    output_folder = os.path.join(output_folder, "ranks")
    os.makedirs(output_folder, exist_ok=True)

    output_file = os.path.join(
        output_folder, "rank_order_feature_importance.csv")
    df_out.to_csv(output_file, index=False)
    print(f"Aggregated feature importance ranking saved to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process Feature Importance file and produce an aggregated rankings CSV."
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

    main(timestamp_default, args.k)
