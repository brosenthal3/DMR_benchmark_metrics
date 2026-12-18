import argparse
import heapq
import json
import math
import os
import re
import tarfile
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score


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


def _normalize_chromosomes(chromosomes):
    return chromosomes.astype(str).str.replace(
        r"^chr", "", case=False, regex=True
    )


def assign_cpg_labels(cpg_df, ground_truth_df, predicted_DMRs_df):
    """
    Label each CpG according to whether it falls inside a ground-truth or
    predicted DMR.

    CpG positions may be in a "position", "pos", or "start" column.
    The DMR dataframes must contain "chr", "start", and "end" columns.
    Intervals use BED-style half-open coordinates: start <= position < end.

    Returns columns: chr, position, ground_truth_label, predicted_label, ground_truth_category. 
    If ground truth has no "category" column, the category values are None.
    """

    # look for the position column in cpg_df
    position_col = next((column for column in ("position", "pos", "start") if column in cpg_df.columns), None,)
    if position_col is None:
        raise ValueError("cpg_df must contain a 'position', 'pos', or 'start' column")

    result = pd.DataFrame({
        "chr": _normalize_chromosomes(cpg_df["chr"]).to_numpy(),
        "position": pd.to_numeric(cpg_df[position_col], errors="raise").to_numpy(),
    })

    chromosomes = result["chr"].to_numpy()
    positions = result["position"].to_numpy()
    ground_truth_labels = np.zeros(len(result), dtype=np.int8)
    predicted_labels = np.zeros(len(result), dtype=np.int8)
    categories = np.full(len(result), None, dtype=object)

    # Keep CpG row indices grouped by chromosome so each chromosome's
    # positions only need to be sorted once.
    cpg_indices_by_chr = {}
    for index, chromosome in enumerate(chromosomes):
        cpg_indices_by_chr.setdefault(chromosome, []).append(index)

    def group_intervals(intervals, interval_categories=None):
        grouped = {}
        for row, (chromosome, start, end) in enumerate(
            intervals.itertuples(index=False, name=None)
        ):
            category = (
                interval_categories[row]
                if interval_categories is not None
                else None
            )
            grouped.setdefault(chromosome, []).append(
                (start, end, row, category)
            )
        return grouped

    ground_truth = _prepare_dmr_intervals(ground_truth_df, "ground_truth_df")
    predictions = _prepare_dmr_intervals(predicted_DMRs_df, "predicted_DMRs_df")
    ground_truth_categories = (
        ground_truth_df["category"].to_numpy(dtype=object)
        if "category" in ground_truth_df.columns
        else None
    )
    ground_truth_intervals = group_intervals(ground_truth, ground_truth_categories)
    predicted_intervals = group_intervals(predictions)

    # Sort CpGs once per chromosome and reuse the order for labels and categories.
    sorted_cpgs_by_chr = {}
    for chromosome, indices in cpg_indices_by_chr.items():
        indices = np.asarray(indices)
        order = np.argsort(positions[indices], kind="stable")
        sorted_indices = indices[order]
        sorted_cpgs_by_chr[chromosome] = (
            sorted_indices,
            positions[sorted_indices],
        )

    def mark_interval_labels(intervals_by_chr, labels):
        for chromosome, (sorted_indices, sorted_positions) in sorted_cpgs_by_chr.items():
            intervals = intervals_by_chr.get(chromosome)
            if not intervals:
                continue

            starts = np.fromiter((item[0] for item in intervals), dtype=float)
            ends = np.fromiter((item[1] for item in intervals), dtype=float)

            # Count interval starts and ends at each CpG boundary. A positive
            # cumulative count means at least one interval covers that CpG.
            left = np.searchsorted(sorted_positions, starts, side="left")
            right = np.searchsorted(sorted_positions, ends, side="left")
            changes = np.zeros(len(sorted_positions) + 1, dtype=np.int64)
            np.add.at(changes, left, 1)
            np.add.at(changes, right, -1)
            labels[sorted_indices] = (np.cumsum(changes[:-1]) > 0).astype(np.int8)

    mark_interval_labels(ground_truth_intervals, ground_truth_labels)
    mark_interval_labels(predicted_intervals, predicted_labels)

    # Resolve overlapping ground-truth categories by original row order, as
    # before. The heap lets each CpG use the earliest still-active interval.
    if "category" in ground_truth_df.columns:
        for chromosome, (sorted_indices, sorted_positions) in sorted_cpgs_by_chr.items():
            intervals = ground_truth_intervals.get(chromosome)
            if not intervals:
                continue

            category_intervals = sorted(
                (item for item in intervals if pd.notna(item[3])),
                key=lambda item: (item[0], item[2]),
            )
            if not category_intervals:
                continue

            active = []
            next_interval = 0

            # Process each distinct position once, then label all duplicate CpGs.
            for position in np.unique(sorted_positions):
                while (
                    next_interval < len(category_intervals)
                    and category_intervals[next_interval][0] <= position
                ):
                    start, end, row, category = category_intervals[next_interval]
                    heapq.heappush(active, (row, end, category))
                    next_interval += 1

                while active and active[0][1] <= position:
                    heapq.heappop(active)

                if active:
                    left = np.searchsorted(sorted_positions, position, side="left")
                    right = np.searchsorted(sorted_positions, position, side="right")
                    categories[sorted_indices[left:right]] = active[0][2]

    result["ground_truth_label"] = ground_truth_labels
    result["predicted_label"] = predicted_labels
    result["ground_truth_category"] = categories
    return result


def calculate_cpg_metrics(cpg_labeled_df):
    """
    Calculate precision, recall, and F1 score for the predicted labels against the ground truth labels.
    """

    y_true = cpg_labeled_df["ground_truth_label"]
    y_pred = cpg_labeled_df["predicted_label"]

    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    metrics = {
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }

    return metrics


def _prepare_dmr_intervals(df, name):
    """Validate and normalize the chromosome and interval columns."""
    required = {"chr", "start", "end"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(sorted(missing))}")

    intervals = df[["chr", "start", "end"]].copy()
    intervals["chr"] = _normalize_chromosomes(intervals["chr"])
    intervals["start"] = pd.to_numeric(intervals["start"], errors="raise")
    intervals["end"] = pd.to_numeric(intervals["end"], errors="raise")

    coordinates = intervals[["start", "end"]].to_numpy().ravel()
    if not all(math.isfinite(value) for value in coordinates):
        raise ValueError(f"{name} contains non-finite interval coordinates")
    if (intervals["end"] <= intervals["start"]).any():
        raise ValueError(f"{name} contains intervals with end <= start")

    return intervals


def _intervals_by_chromosome(intervals):
    """Group intervals by chromosome, sorted by start coordinate."""
    grouped = {}
    for chromosome, start, end in intervals.itertuples(index=False, name=None):
        grouped.setdefault(chromosome, []).append((start, end))

    for chromosome in grouped:
        grouped[chromosome].sort()

    return grouped


def _union_overlap_bases(start, end, intervals):
    """Return bases covered by the union of intervals within [start, end)."""
    overlaps = []

    for other_start, other_end in intervals:
        if other_start >= end:
            break
        if other_end > start:
            overlaps.append((max(start, other_start), min(end, other_end)))

    if not overlaps:
        return 0

    # Merge overlapping ranges so bases are not counted more than once.
    covered = 0
    merged_start, merged_end = overlaps[0]

    for next_start, next_end in overlaps[1:]:
        if next_start <= merged_end:
            merged_end = max(merged_end, next_end)
        else:
            covered += merged_end - merged_start
            merged_start, merged_end = next_start, next_end

    return covered + merged_end - merged_start


def calculate_ground_truth_coverage(ground_truth_df, predicted_DMRs_df):
    """
    Return ground-truth DMR coordinates and the fraction covered by predictions.

    Coverage is the union of overlapping predicted intervals divided by the
    ground-truth interval length.
    """
    truth = _prepare_dmr_intervals(ground_truth_df, "ground_truth_df")
    predictions = _prepare_dmr_intervals(predicted_DMRs_df, "predicted_DMRs_df")
    predictions_by_chr = _intervals_by_chromosome(predictions)

    proportions = []
    for chromosome, start, end in truth.itertuples(index=False, name=None):
        covered = _union_overlap_bases(start, end, predictions_by_chr.get(chromosome, []))
        proportions.append(covered / (end - start))

    # set the new column in the truth dataframe
    truth["proportion_covered"] = proportions
    # add category column if it exists in the original ground_truth_df
    truth["category"] = ground_truth_df.get("category", None)

    return truth[["chr", "start", "end", "proportion_covered", "category"]]


def calculate_predicted_dmr_coverage(predicted_DMRs_df, ground_truth_df):
    """
    Return predicted DMRs with length and coverage-by/of-truth proportions.

    proportion_coverage_by_truth is the fraction of the prediction covered by
    the union of ground-truth intervals. proportion_coverage_of_truth is the
    greatest fraction of any one ground-truth DMR covered by that prediction.
    """
    required_metrics = {"numC", "delta"}
    missing = required_metrics - set(predicted_DMRs_df.columns)
    if missing:
        raise ValueError("predicted_DMRs_df is missing required columns: "+ ", ".join(sorted(missing)))

    predictions = predicted_DMRs_df.copy()
    prediction_intervals = _prepare_dmr_intervals(predicted_DMRs_df, "predicted_DMRs_df")
    predictions[["chr", "start", "end"]] = prediction_intervals[["chr", "start", "end"]]
    predictions["length"] = predictions["end"] - predictions["start"]

    truth = _prepare_dmr_intervals(ground_truth_df, "ground_truth_df")
    truth_by_chr = _intervals_by_chromosome(truth)

    coverage_by_truth = []
    coverage_of_truth = []

    for chromosome, start, end in prediction_intervals.itertuples(index=False, name=None):
        prediction_length = end - start
        chromosome_truth = truth_by_chr.get(chromosome, [])

        # Coverage by truth: union of truth intervals overlapping this prediction.
        covered_prediction_bases = _union_overlap_bases(
            start, end, chromosome_truth
        )
        coverage_by_truth.append(covered_prediction_bases / prediction_length)

        # Coverage of truth: best fraction of an individual truth interval covered.
        best_truth_fraction = 0.0
        for truth_start, truth_end in chromosome_truth:
            overlap = max(0, min(end, truth_end) - max(start, truth_start))
            if overlap:
                best_truth_fraction = max(best_truth_fraction, overlap / (truth_end - truth_start))

        coverage_of_truth.append(best_truth_fraction)

    predictions["proportion_coverage_by_truth"] = coverage_by_truth
    predictions["proportion_coverage_of_truth"] = coverage_of_truth

    columns = [
        "chr", "start", "end", "numC", "length", "delta",
        "proportion_coverage_by_truth", "proportion_coverage_of_truth",
    ]
    return predictions[columns]


def calculate_coverage_metrics(predicted_dmr_coverage_df, ground_truth_coverage_df, threshold):
    """
    Calculate pseudo-precision and pseudo-recall based on coverage thresholds.
    Also returns counts of fragmented and overextended DMRs for reporting.
    """

    # strict precision: predicted DMRs with proportion_coverage_by_truth > threshold and proportion_coverage_of_truth > threshold
    predicted_dmr_coverage_df["label_by_truth"] = predicted_dmr_coverage_df["proportion_coverage_by_truth"] > threshold
    predicted_dmr_coverage_df["label_of_truth"] = predicted_dmr_coverage_df["proportion_coverage_of_truth"] > threshold
    predicted_dmr_coverage_df["true_positive"] = predicted_dmr_coverage_df["label_by_truth"] & predicted_dmr_coverage_df["label_of_truth"]

    # count as true positive if both are true
    true_positives_count = predicted_dmr_coverage_df[predicted_dmr_coverage_df["true_positive"]].shape[0]
    pseudo_precision = true_positives_count / predicted_dmr_coverage_df.shape[0] if predicted_dmr_coverage_df.shape[0] > 0 else 0.0

    # compute counts of fragmented and overextended DMRs for reporting 
    fragmented_dmr_count = predicted_dmr_coverage_df[(predicted_dmr_coverage_df["label_by_truth"]) & (~predicted_dmr_coverage_df["label_of_truth"])].shape[0]
    overextended_dmr_count = predicted_dmr_coverage_df[(~predicted_dmr_coverage_df["label_by_truth"]) & (predicted_dmr_coverage_df["label_of_truth"])].shape[0]

    # compute pseudo-recall as the proportion of ground truth DMRs that have proportion_covered > threshold
    pseudo_recall = ground_truth_coverage_df[ground_truth_coverage_df["proportion_covered"] > threshold].shape[0] / ground_truth_coverage_df.shape[0] if ground_truth_coverage_df.shape[0] > 0 else 0.0

    results = {
        "pseudo_precision": pseudo_precision,
        "pseudo_recall": pseudo_recall,
        "fragmented_dmr_count": fragmented_dmr_count,
        "overextended_dmr_count": overextended_dmr_count
    }

    return results


def save_and_format_predicted_DMRs(predicted_DMRs_path, output_dir, output_filename):
    """
    Save the predicted DMRs file to the output directory and format it as a BED file.
    """
    predicted_DMRs_df = pd.read_csv(predicted_DMRs_path, sep="\t", header=detect_header(predicted_DMRs_path))
    predicted_DMRs_df = rename_bed_columns(predicted_DMRs_df)
    predicted_DMRs_df["length"] = predicted_DMRs_df["end"] - predicted_DMRs_df["start"]
    predicted_DMRs_df = predicted_DMRs_df[["chr", "start", "end", "numC", "length", "delta"]]

    # Save the predicted DMRs dataframe to a TSV file in the output directory
    predicted_DMRs_df.to_csv(os.path.join(output_dir, "predicted_DMRs_formatted.tsv"), index=False, sep="\t")

    # Zip the output directory into a tar.gz file
    with tarfile.open(output_filename, "w:gz") as tar:
        tar.add(output_dir, arcname=os.path.basename(output_dir))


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
        cpg_file = None
        for root, dirs, files in os.walk(temp_dir):
            for file in files:
                if re.match(r"ground_truth.*\.txt$", file):
                    ground_truth_file = os.path.join(root, file)
                if re.match("metilene.tsv$", file):
                    cpg_file = os.path.join(root, file)
            if ground_truth_file and cpg_file:
                break

        if not ground_truth_file:
            return None

        # read ground truth file into a pandas dataframe
        header = detect_header(ground_truth_file)
        ground_truth_df = pd.read_csv(ground_truth_file, sep="\t", header=header)

        # read CpG file into a pandas dataframe
        cpg_df = pd.read_csv(cpg_file, sep="\t", header=0)

    # read predicted DMRs file into a pandas dataframe
    header = detect_header(predicted_DMRs_path)
    predicted_DMRs_df = pd.read_csv(predicted_DMRs_path, sep="\t", header=header)

    # rename columns of both dataframes to standard names
    ground_truth_df = rename_bed_columns(ground_truth_df)
    predicted_DMRs_df = rename_bed_columns(predicted_DMRs_df)

    print("Ground truth file:", ground_truth_file)
    print("Predicted DMRs file:", predicted_DMRs_path)  
    print("CpG file:", cpg_file)

    print("------ Computing metrics for predicted DMRs ------")

    # calculate coverage-based metrics for a threshold of 80% coverage
    predicted_dmr_coverage_df = calculate_predicted_dmr_coverage(predicted_DMRs_df, ground_truth_df)
    ground_truth_coverage_df = calculate_ground_truth_coverage(ground_truth_df, predicted_DMRs_df)
    coverage_metrics = calculate_coverage_metrics(predicted_dmr_coverage_df, ground_truth_coverage_df, threshold=0.8)
    print("Coverage metrics calculated:", coverage_metrics)

    # calculate binary classification metrics for CpG sites
    cpg_labeled_df = assign_cpg_labels(cpg_df, ground_truth_df, predicted_DMRs_df)
    cpg_metrics = calculate_cpg_metrics(cpg_labeled_df)
    print("CpG metrics calculated:", cpg_metrics)

    # Save output files to output directory
        # - three tsv files with: CpG labeled df, predicted DMR coverage df, ground truth coverage df
        # - one json file with: coverage metrics, CpG metrics
    cpg_labeled_df.to_csv(os.path.join(output_dir, "cpg_labeled.tsv"), index=False, sep="\t")
    predicted_dmr_coverage_df.to_csv(os.path.join(output_dir, "predicted_dmr_coverage.tsv"), index=False, sep="\t")
    ground_truth_coverage_df.to_csv(os.path.join(output_dir, "ground_truth_coverage.tsv"), index=False, sep="\t")
    metrics = {
        "coverage": coverage_metrics,
        "cpg": cpg_metrics
    }
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)

    # zip the output directory into a tar.gz file
    with tarfile.open(output_filename, "w:gz") as tar:
        tar.add(output_dir, arcname=os.path.basename(output_dir))

    return metrics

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
    argument_parser.add_argument("--methods.called_DMRs", dest="predicted_DMRs")

    args = argument_parser.parse_args()
    print("Arguments received:", args)
    data_tar = args.data
    predicted_DMRs_path = args.predicted_DMRs

    # create output directory to gzip later
    output_filename = args.output.split("metrics=")[1]
    output_dir = output_filename.replace(".tar.gz", "")
    os.makedirs(output_dir, exist_ok=True)

    metrics = main(data_tar, predicted_DMRs_path, output_dir, output_filename)

    if metrics is not None:
        print(f"Metrics calculated successfully, saved to {output_filename}.")
    else:
        print("No ground truth file found in the data tarball. Metrics calculation skipped.")
        save_and_format_predicted_DMRs(predicted_DMRs_path, output_dir, output_filename)