import os
import re
import pandas as pd
import io
import argparse
from config import FEATURE_LIST as FEATURE_ORDER


def update_df_with_feature_number(df, number):
    """
    Reset the DataFrame index (making the original index a column)
    and insert a new column "Number of Features" as the first column.
    """
    df = df.reset_index()  # Original index becomes a column named "index"
    df.insert(0, "Number of Features", number)
    # Use "Number of Features" as the new index.
    df.set_index("Number of Features", inplace=True)
    return df


def convert_lines_to_df(lines):
    """
    Convert a list of CSV lines (a header row and subsequent data rows)
    into a pandas DataFrame.
    """
    csv_string = "".join(lines)
    try:
        df = pd.read_csv(io.StringIO(csv_string), index_col=0)
    except Exception as e:
        print("Error converting lines to DataFrame:", e)
        df = None
    return df


def process_block_sections(lines, number_of_features):
    """
    Process the lines within a block (after any block delimiter) into a dictionary.
    Each section starts with a line that contains only the section name,
    immediately followed by a header row and then data rows.
    After converting each section into a DataFrame, update it with the file's
    Number of Features.
    """
    sections = {}
    current_section_name = "Pred_Tru_Prob"
    current_section_lines = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip() == "":
            i += 1
            continue

        # Check if the line qualifies as a section header.
        # We assume a section header is a line that does NOT contain a comma.
        if "," not in line:
            if current_section_name is not None and current_section_lines:
                df = convert_lines_to_df(current_section_lines)
                if df is not None and number_of_features is not None:
                    df = update_df_with_feature_number(df, number_of_features)
                sections[current_section_name] = df
                current_section_lines = []

            current_section_name = line.strip()
            i += 1
            if i < len(lines):
                current_section_lines.append(lines[i])
            else:
                break
        else:
            current_section_lines.append(line)
        i += 1

    if current_section_name is not None and current_section_lines:
        df = convert_lines_to_df(current_section_lines)
        if df is not None and number_of_features is not None:
            df = update_df_with_feature_number(df, number_of_features)
        sections[current_section_name] = df
    return sections


def process_file(file_path, file_number):
    """
    Process a single CSV file into blocks.
    Standard blocks start with a line matching "Sample Index:[D]".
    The final (special) block does not have such a line and should contain only the
    "Feature Importance" section.

    Returns:
        standard_blocks: global dict { "Sample Index:[D]" : [ {section: df, ...}, ... ] }
        special_blocks: global dict { "Feature Importance" : [ df, ... ] }
    """
    with open(file_path, 'r') as f:
        lines = f.readlines()

    blocks = []  # List of tuples: (is_standard, block_lines)
    current_block = []
    # We'll consider a block as standard if it starts with "Sample Index:"
    for line in lines:
        if line.strip() == "":
            continue  # skip redundant blank lines
        # Check if line is a block delimiter
        if re.match(r"^Sample Index:\s?\d+$", line.strip()):
            if current_block:
                # Append previous block.
                # Determine standard vs special by checking the first line.
                is_standard = bool(
                    re.match(r"^Sample Index:\s?\d+$", current_block[0].strip()))
                blocks.append((is_standard, current_block))
                current_block = []
            current_block.append(line)
        elif re.match(r"^Feature Importance\s?$", line.strip()):
            # Special block: "Feature Importance" section
            if current_block:
                blocks.append((True, current_block))
                current_block = []
            current_block.append(line)
        else:
            current_block.append(line)
    if current_block:
        is_standard = bool(
            re.match(r"^Sample Index:\s?\d+$", current_block[0].strip()))
        blocks.append((is_standard, current_block))

    # Global aggregation dictionaries
    # Key: "Sample Index:[D]", Value: list of inner dicts for that block
    standard_blocks = {}
    special_blocks = {}  # Key: "Feature Importance", Value: list of DataFrame contents

    for is_standard, block_lines in blocks:
        if is_standard:
            # First line is the block identifier, e.g., "Sample Index:123"
            sample_index = block_lines[0].strip()
            inner_dict = process_block_sections(block_lines[1:],
                                                file_number)  # Process the remaining lines in the block
            if sample_index in standard_blocks:
                standard_blocks[sample_index].append(inner_dict)
            else:
                standard_blocks[sample_index] = [inner_dict]
        else:
            # Special block: it should contain the "Feature Importance" section.
            inner_dict = process_block_sections(block_lines, file_number)
            fi_df = inner_dict.get("Feature Importance")
            if fi_df is not None:
                if "Feature Importance" in special_blocks:
                    special_blocks["Feature Importance"].append(fi_df)
                else:
                    special_blocks["Feature Importance"] = [fi_df]
    return standard_blocks, special_blocks


def output_standard_blocks(standard_blocks, output_folder):
    """
    For each standard block, aggregate sections by sample index.
    For each sample index and for each section, concatenate the DataFrames from all blocks
    and save the aggregated data to a CSV file.
    Files are saved in the following folder structure:
        ./[Section Name]/[Sample_Index_[D]]/sample_id_[D]_[Section Name].csv
    """
    # Aggregate data: { sample_index: { section_name: [list of DataFrames] } }
    aggregated_data = {}

    for sample_index, blocks_list in standard_blocks.items():
        match = re.search(r"(\d+)", sample_index)
        sample_id = match.group(1) if match else sample_index

        if sample_index not in aggregated_data:
            aggregated_data[sample_index] = {}

        for block_dict in blocks_list:
            for section_name, df in block_dict.items():
                if df is not None:
                    aggregated_data[sample_index].setdefault(
                        section_name, []).append(df)

    # Write each aggregated DataFrame to its corresponding file.
    for sample_index, sections_dict in aggregated_data.items():
        match = re.search(r"(\d+)", sample_index)
        sample_id = match.group(1) if match else sample_index

        for section_name, df_list in sections_dict.items():
            # Concatenate DataFrames for the same section and sample index.
            aggregated_df = pd.concat(df_list, ignore_index=False)
            section_name_clean = section_name.replace(" ", "_")
            # Create directory: output_folder/section_name_clean/Sample_Index_[sample_id]
            section_dir = os.path.join(
                output_folder, section_name_clean, f"Sample_Index_{sample_id}")
            os.makedirs(section_dir, exist_ok=True)
            output_filename = f"sample_id_{sample_id}_{section_name_clean}.csv"
            output_path = os.path.join(section_dir, output_filename)
            if section_name_clean.lower() == "summary":
                # Reorder the features (i.e., columns)
                aggregated_df = aggregated_df[FEATURE_ORDER]
            aggregated_df.to_csv(output_path, index=True)
    print("Aggregated standard section CSV files written to:", output_folder)


def output_special_blocks(special_blocks, output_folder):
    """
    Write the aggregated special block (Feature Importance) to an output file.
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    output_path = os.path.join(output_folder, "Feature_Importance.csv")
    with open(output_path, 'w') as f:
        f.write("Special Block: Feature Importance\n\n")
        for idx, df in enumerate(special_blocks.get("Feature Importance", []), 1):
            f.write(f"--- Instance {idx} ---\n")
            if df is not None:
                f.write(df.to_csv(index=True))
            else:
                f.write(
                    "Error converting Feature Importance section to DataFrame.\n")
            f.write("\n")
    print("Special block output written to:", output_path)


def main(timestamp_default):
    # adjust as needed
    if 'explanations' not in os.listdir('.'):
        folder_path = f"../explanations/shap/{timestamp_default}/"
    else:
        folder_path = f"./explanations/shap/{timestamp_default}/"

    # For output, create an "output" folder in the same directory.
    output_folder = os.path.join(folder_path, "output")

    # Global aggregation dictionaries for all files.
    global_standard_blocks = {}
    global_special_blocks = {}

    # Process each CSV file in the folder.
    # Collect file names and sort them.

    # Filter CSV files and sort them by the ascending leading number.
    csv_files = [f for f in os.listdir(folder_path) if f.endswith(".csv")]
    csv_files.sort(key=lambda x: int(
        re.match(r'^(\d+)_features_', x).group(1)))

    # Process each CSV file in sorted order.
    for filename in csv_files:
        file_path = os.path.join(folder_path, filename)
        # Extract the file number from the filename.
        file_number = int(re.match(r'^(\d+)_features_', filename).group(1))
        print("Processing file:", file_path,
              "with Number of Features =", file_number)
        standard_blocks, special_blocks = process_file(file_path, file_number)

        # Merge standard blocks.
        for key, block_list in standard_blocks.items():
            if key in global_standard_blocks:
                global_standard_blocks[key].extend(block_list)
            else:
                global_standard_blocks[key] = block_list

        # Merge special blocks.
        if "Feature Importance" in special_blocks:
            if "Feature Importance" in global_special_blocks:
                global_special_blocks["Feature Importance"].extend(
                    special_blocks["Feature Importance"])
            else:
                global_special_blocks["Feature Importance"] = special_blocks["Feature Importance"]

    # Write output to files.
    output_standard_blocks(global_standard_blocks, output_folder)
    output_special_blocks(global_special_blocks, output_folder)

    # For demonstration, you can also print keys.
    print("\nGlobal Standard Blocks Keys:",
          list(global_standard_blocks.keys()))
    print("Global Special Blocks Keys:", list(global_special_blocks.keys()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Parse SHAP output CSV files and aggregate results.")
    parser.add_argument(
        '--timestamp', type=str, default='_2025_02_06_23_58_49.992344',
        help='Timestamp to identify the folder containing SHAP output files.')
    args = parser.parse_args()
    # Use the provided timestamp or a default one.
    timestamp = args.timestamp if args.timestamp else '_2025_02_06_23_58_49.992344'
    timestamp_default = timestamp if timestamp.startswith(
        '_') else f"_{timestamp}"
    main(timestamp_default)
