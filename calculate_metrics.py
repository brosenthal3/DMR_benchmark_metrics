import argparse
import os
import tarfile
import tempfile
import re
import pandas as pd

def detect_header(file_path):
    """
    Reads first line of the file and checks if it contains "start" and "end" columns.
    Returns 0 if header is detected, None otherwise, so can be used as the header argument in pd.read_csv() function.
    """
    with open(file_path, "r") as f:
        first_line = f.readline().strip()
        if "start" in first_line and "end" in first_line:
            return 0
    return None

def rename_bed_columns(df):
    """
    Renames the columns of a BED file dataframe to standard names: "chr", "start", "end", and any additional columns.
    """
    df.columns = ["chr", "start", "end"] + df.columns[3:].tolist()
    return df

def main(data_tar, predicted_DMRs_path, output_dir, output_filename):
    # create temp directory for extracted data
    with tempfile.TemporaryDirectory() as temp_dir:
        # extract the tar.gz file to directory
        print("Retrieving data from:", data_tar)
        print("Extracting data to:", temp_dir)
        with tarfile.open(data_tar, "r:gz") as tar:
            tar.extractall(path=temp_dir)

        # recursively find ground truth directory in the extracted folder
        ground_truth_file = None
        for root, dirs, files in os.walk(temp_dir):
            for file in files:
                if re.match(r"ground_truth.*\.txt$", file):
                    ground_truth_file = os.path.join(root, file)
                    break
            if ground_truth_file:
                break
        
        # ground truth cyberDMR sim:    
            # chr	start	end	CpG_count	treatment_methylation	control_methylation	mean_delta_methylation	category
        # ground truth metilene sim:
            # no headers:
            # chr10	21671067	21671916	-0.8028824	502298	502321	0
            # I guess:
            # chr	start	end	mean_delta_methylation	treatment_methylation	control_methylation	category

        # read ground truth file into a pandas dataframe
        header = detect_header(ground_truth_file)
        ground_truth_df = pd.read_csv(ground_truth_file, sep="\t", header=header)

    # read predicted DMRs file into a pandas dataframe
    header = detect_header(predicted_DMRs_path)
    predicted_DMRs_df = pd.read_csv(predicted_DMRs_path, sep="\t", header=header)

    # rename columns of both dataframes to standard names
    ground_truth_df = rename_bed_columns(ground_truth_df)
    predicted_DMRs_df = rename_bed_columns(predicted_DMRs_df)

    print("Ground truth file:", ground_truth_file)
    print(ground_truth_df.head())

    print("Predicted DMRs file:", predicted_DMRs_path)  
    print(predicted_DMRs_df.head())


if __name__ == "__main__":
# Expect main arguments as:
    # --output metrics=<output_metrics_name>.tar.gz
    # --data <path_to_data_tar.gz>
    # --predicted_DMRs <path_to_predicted_DMRs.bed>

    argument_parser = argparse.ArgumentParser(description="Run simulation script")
    argument_parser.add_argument("--output_dir")
    argument_parser.add_argument("--name")
    argument_parser.add_argument("--output")
    argument_parser.add_argument("--data")
    argument_parser.add_argument("--predicted_DMRs")

    args = argument_parser.parse_args()
    data_tar = args.data
    predicted_DMRs_path = args.predicted_DMRs

    # create output directory to gzip later
    output_filename = args.output.split("metrics=")[1]
    output_dir = output_filename.replace(".tar.gz", "")
    os.makedirs(output_dir, exist_ok=True)

    main(data_tar, predicted_DMRs_path, output_dir, output_filename)
