import os
import re
import argparse
import pandas as pd
import io


def is_section_name(line):
    """
    Return True if the given line is a section name.
    Expected section names are:
      - "Sample Index: [D]. Number of CFs Planned: 10"
      - "Sorted Local Importance. Number of CFs Planned: [D]"
      - "Global Importance. Number of CFs per Each: [D]"
    (The [D] are one or more digits.)
    """
    patterns = [
        r"^Sample Index:\s*\d+\.\s*Number of CFs Plann?ed:\s*\d+$",
        r"^Sorted Local Importance\. Number of CFs Plann?ed:\s*\d+$",
        r"^Elements Sorted by Local Importance$",
        r"^Global Importance\. Number of CFs per Each:\s*\d+$"
    ]
    for pat in patterns:
        if re.match(pat, line):
            return True
    return False


def process_counterfactual_file(file_path):
    """
    Processes one counterfactual output file.

    Returns two objects:
      - local_dict: a dictionary mapping sample_id (string) to a list of local importance DataFrames.
      - global_list: a list of global importance DataFrames found in the file.

    The file is assumed to contain blocks delimited by section names.
      - A block starts with a section like "Sample Index: [D]. Number of CFs Planned: 10"
        (this determines the sample id).
      - Later in the block, a section "Sorted Local Importance. Number of CFs Plann?ed: [D]" appears;
        immediately below is a CSV-formatted DataFrame (one row) containing sorted local importance scores.
      - At the end of the file, there might be one or more "Global Importance. Number of CFs per Each: [D]" sections.

    Lines prior to the first section name are skipped.

    **Note:** If a line contains "Elements Sorted by Local Importance", it is skipped.
    """
    aggregated_local = {}  # sample_id -> list of DataFrames
    aggregated_global = []  # list of DataFrames
    current_sample = None
    # Extract the learning number from the file name.
    number_of_features = re.match(r"^(\d+)_features__\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}\.\d{6}\.csv$",
                                  os.path.basename(file_path))
    if number_of_features:
        number_of_features = int(number_of_features.group(1))
    else:
        number_of_features = "Unknown"

    with open(file_path, 'r') as f:
        lines = f.readlines()

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        # Skip blank lines.
        if not line:
            i += 1
            continue

        # Skip sections with "Elements Sorted by Local Importance"
        if "Elements Sorted by Local Importance" in line:
            i += 1
            continue

        if is_section_name(line):
            # Check if this is the start of a sample block.
            m_sample = re.match(
                r"^Sample Index:\s*(\d+)\.\s*Number of CFs Plann?ed:\s*\d+$", line)
            if m_sample:
                current_sample = m_sample.group(1)
                i += 1
                continue

            # Check if this is the Sorted Local Importance section.
            m_local = re.match(
                r"^Sorted Local Importance\. Number of CFs Plann?ed:\s*(\d+)$", line)
            if m_local:
                csv_lines = []
                i += 1
                while i < n:
                    next_line = lines[i].strip()
                    if not next_line:
                        i += 1
                        continue
                    if is_section_name(next_line):
                        break
                    csv_lines.append(lines[i])
                    i += 1
                if csv_lines and current_sample is not None:
                    csv_string = "".join(csv_lines)
                    try:
                        df = pd.read_csv(io.StringIO(csv_string))
                    except Exception as e:
                        print(
                            f"Error parsing CSV for local importance for sample {current_sample}: {e}")
                        df = None
                    if df is not None:
                        df.insert(0, "Number of Features", number_of_features)
                        aggregated_local.setdefault(
                            current_sample, []).append(df)
                continue

            # Check if this is the Global Importance section.
            m_global = re.match(
                r"^Global Importance\. Number of CFs per Each:\s*(\d+)$", line)
            if m_global:
                csv_lines = []
                i += 1
                while i < n:
                    next_line = lines[i].strip()
                    if not next_line:
                        i += 1
                        continue
                    if is_section_name(next_line):
                        break
                    csv_lines.append(lines[i])
                    i += 1
                if csv_lines:
                    csv_string = "".join(csv_lines)
                    try:
                        df_global = pd.read_csv(io.StringIO(csv_string))
                    except Exception as e:
                        print(f"Error parsing CSV for global importance: {e}")
                        df_global = None
                    if df_global is not None:
                        # Drop the first column (index) if it is unnamed.
                        if df_global.columns[0] == "Unnamed: 0":
                            df_global = df_global.drop(columns="Unnamed: 0")
                        df_global.insert(
                            0, "Number of Features", number_of_features)
                        aggregated_global.append(df_global)
                continue
        else:
            i += 1

    return aggregated_local, aggregated_global


def merge_aggregated_results(file_list):
    """
    Process multiple counterfactual output files and merge their aggregated results.
    Returns:
      - merged_local: dictionary mapping sample_id to a list of DataFrames merged across files.
      - merged_global: list of global importance DataFrames merged across files.
    """
    merged_local = {}
    merged_global = []
    for f in file_list:
        local_dict, global_list = process_counterfactual_file(f)
        # Merge local importance:
        for sample, df_list in local_dict.items():
            if sample in merged_local:
                merged_local[sample].extend(df_list)
            else:
                merged_local[sample] = df_list
        # Merge global importance:
        merged_global.extend(global_list)
    return merged_local, merged_global


def output_aggregated_local(aggregated_local, output_folder):
    """
    For each sample in aggregated_local (mapping sample_id to a list of DataFrames),
    concatenate the DataFrames (assumed to have the same columns), add a column "Sample"
    indicating the sample id, then combine results for all samples into one DataFrame,
    and save to a CSV file.
    """
    records = []
    for sample, df_list in aggregated_local.items():
        try:
            agg_df = pd.concat(df_list, ignore_index=False)
        except Exception as e:
            print(f"Error concatenating dataframes for sample {sample}: {e}")
            continue
        # agg_df.insert(0, "Sample", sample)
        # Change the second column name to "Sample"
        temp = list(agg_df.columns)
        temp[1] = "Sample"
        agg_df.columns = temp
        records.append(agg_df)
    if records:
        final_df = pd.concat(records, ignore_index=False)
        os.makedirs(output_folder, exist_ok=True)
        output_path = os.path.join(
            output_folder, "aggregated_local_importance.csv")
        final_df.to_csv(output_path, index=False)
        print(f"Aggregated local importance saved to {output_path}")
    else:
        print("No local importance data to aggregate.")


def output_aggregated_global(aggregated_global, output_folder):
    """
    Concatenate all global importance DataFrames and save to a CSV file.
    """
    if aggregated_global:
        try:
            final_df = pd.concat(aggregated_global, ignore_index=True)
        except Exception as e:
            print(f"Error concatenating global importance dataframes: {e}")
            return
        os.makedirs(output_folder, exist_ok=True)
        output_path = os.path.join(
            output_folder, "aggregated_global_importance.csv")
        final_df.to_csv(output_path, index=False)
        print(f"Aggregated global importance saved to {output_path}")
    else:
        print("No global importance data to aggregate.")


def main(default_path=None):
    # adjust as needed
    if 'explanations' not in os.listdir('.'):
        folder_path = f"../explanations/cf/{timestamp_default}/"
    else:
        folder_path = f"./explanations/cf/{timestamp_default}/"

    # For output, create an "output" folder in the same directory.
    output_folder = os.path.join(folder_path, "output")

    file_pattern = r'^(\d+)_features__\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}\.\d{6}\.csv$'
    file_pattern = re.compile(file_pattern)
    csv_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path)
                 if f.endswith(".csv") and file_pattern.match(f)]
    if not csv_files:
        print("No counterfactual output files found matching the pattern.")
        return

    # Sort the files by ascending order of the leading number.
    csv_files.sort(key=lambda f: int(
        file_pattern.match(os.path.basename(f)).group(1)))
    print("Processing files in order:")
    for f in csv_files:
        print(f)

    # Process each file and merge aggregated results.
    merged_local, merged_global = merge_aggregated_results(csv_files)

    # Save aggregated local importance.
    output_aggregated_local(merged_local, output_folder)
    # Save aggregated global importance.
    output_aggregated_global(merged_global, output_folder)


if __name__ == "__main__":
    timestamp_default = '_2025_02_06_23_58_49.992344'
    parser = argparse.ArgumentParser(
        description="Process counterfactual output files.")
    parser.add_argument('--timestamp', type=str, default=timestamp_default,
                        help="Timestamp for the folder containing counterfactual output files.")
    args = parser.parse_args()
    timestamp_default = args.timestamp
    if not timestamp_default.startswith('_'):
        timestamp_default = '_' + timestamp_default
    main(timestamp_default)
