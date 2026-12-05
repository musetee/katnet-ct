"""
Train/Val/Test split generator for Mayo LDCT dataset.

Performs patient-level split to prevent data leakage:
- No patient appears in multiple splits
- Each split assignment is deterministic (reproducible)
- Supports manual split specification or automatic assignment

Usage:
    python -m KatNet.dataset.split_generator --manifest processed_mayo/manifest.csv \
        --output-dir processed_mayo \
        --train-patients "c002,c004,c016" \
        --val-patients "c030" \
        --test-patients "c050"
"""

import argparse
import csv
import logging
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import pandas as pd
import numpy as np

from KatNet.logging_utils import add_logging_arguments, configure_logging_from_args


logger = logging.getLogger(__spec__.name if __spec__ is not None else __name__)


def parse_patient_list(patient_string: Optional[str]) -> Set[str]:
    """
    Parse comma-separated patient IDs.
    
    Parameters
    ----------
    patient_string : str or None
        Comma-separated patient IDs (e.g., "c002,c004,c016") or None
        
    Returns
    -------
    patients : Set[str]
        Set of patient IDs (uppercase)
    """
    
    if patient_string is None:
        return set()
    
    patients = {p.strip().upper() for p in patient_string.split(",")}
    return patients


def automatic_split(
    unique_patients: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: Optional[int] = None,
) -> Tuple[Set[str], Set[str], Set[str]]:
    """
    Automatically split patients into train/val/test.
    
    Parameters
    ----------
    unique_patients : np.ndarray
        Array of unique patient IDs
    train_ratio : float
        Fraction for training (default 0.7)
    val_ratio : float
        Fraction for validation (default 0.15)
    test_ratio : float
        Fraction for testing (default 0.15)
    seed : int or None
        Random seed for reproducibility
        
    Returns
    -------
    train_patients, val_patients, test_patients : Tuple[Set, Set, Set]
        Sets of patient IDs for each split
    """
    
    # Validate ratios
    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0):
        raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")
    
    # Shuffle patients
    rng = np.random.RandomState(seed)
    shuffled = rng.permutation(unique_patients)
    
    n_total = len(shuffled)
    n_train = max(1, int(n_total * train_ratio))
    n_val = max(1, int(n_total * val_ratio))
    n_test = n_total - n_train - n_val
    
    train_patients = set(shuffled[:n_train])
    val_patients = set(shuffled[n_train:n_train + n_val])
    test_patients = set(shuffled[n_train + n_val:])
    
    return train_patients, val_patients, test_patients


def validate_split(
    train_patients: Set[str],
    val_patients: Set[str],
    test_patients: Set[str],
    manifest_df: pd.DataFrame,
) -> Tuple[bool, List[str]]:
    """
    Validate split for consistency and coverage.
    
    Parameters
    ----------
    train_patients, val_patients, test_patients : Set[str]
        Patient sets for each split
    manifest_df : pd.DataFrame
        Manifest DataFrame
        
    Returns
    -------
    is_valid : bool
        Whether split is valid
    errors : List[str]
        List of validation errors
    """
    
    errors = []
    
    # Check for overlap
    train_val_overlap = train_patients & val_patients
    if train_val_overlap:
        errors.append(f"Overlap between train and val: {train_val_overlap}")
    
    train_test_overlap = train_patients & test_patients
    if train_test_overlap:
        errors.append(f"Overlap between train and test: {train_test_overlap}")
    
    val_test_overlap = val_patients & test_patients
    if val_test_overlap:
        errors.append(f"Overlap between val and test: {val_test_overlap}")
    
    # Check coverage of all patients in manifest
    all_split_patients = train_patients | val_patients | test_patients
    manifest_patients = set(manifest_df["patient_id"].unique())
    
    missing = manifest_patients - all_split_patients
    if missing:
        errors.append(f"Patients in manifest but not in split: {missing}")
    
    unneeded = all_split_patients - manifest_patients
    if unneeded:
        errors.append(f"Patients in split but not in manifest: {unneeded}")
    
    is_valid = len(errors) == 0
    return is_valid, errors


def assign_split_to_manifest(
    manifest_df: pd.DataFrame,
    train_patients: Set[str],
    val_patients: Set[str],
    test_patients: Set[str],
) -> pd.DataFrame:
    """
    Add 'split' column to manifest based on patient assignment.
    
    Parameters
    ----------
    manifest_df : pd.DataFrame
        Manifest DataFrame
    train_patients, val_patients, test_patients : Set[str]
        Patient sets for each split
        
    Returns
    -------
    manifest_df : pd.DataFrame
        Manifest DataFrame with added 'split' column
    """
    
    def get_split(patient_id):
        patient_id = str(patient_id).upper()
        if patient_id in train_patients:
            return "train"
        elif patient_id in val_patients:
            return "val"
        elif patient_id in test_patients:
            return "test"
        else:
            return "unknown"
    
    manifest_df = manifest_df.copy()
    manifest_df["split"] = manifest_df["patient_id"].apply(get_split)
    
    # Check for unknowns
    unknown = manifest_df[manifest_df["split"] == "unknown"]
    if len(unknown) > 0:
        logger.warning(f"Found {len(unknown)} entries with unknown split assignment")
    
    return manifest_df


def write_split_manifests(
    manifest_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """
    Write separate manifest CSVs for train/val/test splits.
    
    Parameters
    ----------
    manifest_df : pd.DataFrame
        Manifest DataFrame with 'split' column
    output_dir : Path
        Output directory
    """
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fieldnames = list(manifest_df.columns)
    
    for split_name in ["train", "val", "test"]:
        split_df = manifest_df[manifest_df["split"] == split_name]
        
        output_path = output_dir / f"manifest_{split_name}.csv"
        split_df.to_csv(output_path, index=False)
        
        n_entries = len(split_df)
        n_patients = len(split_df["patient_id"].unique())
        logger.info(
            f"Wrote manifest_{split_name}.csv: "
            f"{n_entries} entries from {n_patients} patients"
        )


def print_split_statistics(manifest_df: pd.DataFrame) -> None:
    """
    Print statistics about split assignment.
    
    Parameters
    ----------
    manifest_df : pd.DataFrame
        Manifest DataFrame with 'split' column
    """
    
    logger.info("=" * 70)
    logger.info("Split Statistics")
    logger.info("=" * 70)
    
    for split_name in ["train", "val", "test"]:
        split_df = manifest_df[manifest_df["split"] == split_name]
        
        n_entries = len(split_df)
        n_patients = len(split_df["patient_id"].unique())
        n_views_mean = split_df["num_views"].mean()
        n_views_std = split_df["num_views"].std()
        
        logger.info(f"\n{split_name.upper()}:")
        logger.info(f"  Entries: {n_entries}")
        logger.info(f"  Patients: {n_patients}")
        logger.info(f"  Avg views/image: {n_views_mean:.1f} ± {n_views_std:.1f}")
        
        # Patient breakdown
        patients = sorted(split_df["patient_id"].unique())
        logger.info(f"  Patients: {', '.join(patients)}")


def main():
    parser = argparse.ArgumentParser(
        description="Split Mayo LDCT dataset into train/val/test by patient"
    )
    parser.add_argument(
        "--manifest",
        type=str,
        required=True,
        help="Path to manifest CSV (e.g., processed_mayo/manifest.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for split manifests",
    )
    
    # Manual split specification
    parser.add_argument(
        "--train-patients",
        type=str,
        default=None,
        help="Comma-separated list of train patient IDs (e.g., 'c002,c004,c016')",
    )
    parser.add_argument(
        "--val-patients",
        type=str,
        default=None,
        help="Comma-separated list of val patient IDs",
    )
    parser.add_argument(
        "--test-patients",
        type=str,
        default=None,
        help="Comma-separated list of test patient IDs",
    )
    
    # Automatic split
    parser.add_argument(
        "--auto-split",
        action="store_true",
        help="Use automatic split if manual assignment not provided",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="Fraction for training (default 0.7)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Fraction for validation (default 0.15)",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="Fraction for testing (default 0.15)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    
    add_logging_arguments(parser)
    
    args = parser.parse_args()
    
    log_path = configure_logging_from_args(
        args,
        default_log_file=Path(args.output_dir) / "katnet.log",
    )
    if log_path is not None:
        logger.info("Diagnostic log: %s", log_path)
    
    # Load manifest
    logger.info(f"Loading manifest from {args.manifest}...")
    manifest_df = pd.read_csv(args.manifest)
    logger.info(f"Loaded {len(manifest_df)} entries from {manifest_df['patient_id'].nunique()} patients")
    
    # Determine split
    unique_patients = manifest_df["patient_id"].unique()
    
    train_patients = parse_patient_list(args.train_patients)
    val_patients = parse_patient_list(args.val_patients)
    test_patients = parse_patient_list(args.test_patients)
    
    # If manual split not fully specified, use automatic split
    if len(train_patients | val_patients | test_patients) < len(unique_patients):
        if args.auto_split:
            logger.info(
                f"Using automatic split with ratios "
                f"train={args.train_ratio} val={args.val_ratio} test={args.test_ratio}"
            )
            train_patients, val_patients, test_patients = automatic_split(
                unique_patients,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
                seed=args.seed,
            )
        else:
            raise ValueError(
                "Manual split not fully specified and --auto-split not enabled. "
                "Please provide all three split groups or use --auto-split."
            )
    
    # Validate split
    is_valid, errors = validate_split(train_patients, val_patients, test_patients, manifest_df)
    if not is_valid:
        logger.error("Split validation failed:")
        for error in errors:
            logger.error(f"  - {error}")
        raise ValueError("Invalid split assignment")
    
    logger.info("Split validation passed")
    
    # Assign split to manifest
    manifest_df = assign_split_to_manifest(
        manifest_df, train_patients, val_patients, test_patients
    )
    
    # Write split manifests
    output_dir = Path(args.output_dir)
    write_split_manifests(manifest_df, output_dir)
    
    # Print statistics
    print_split_statistics(manifest_df)
    
    # Write combined manifest with split column
    combined_output = output_dir / "manifest_with_split.csv"
    manifest_df.to_csv(combined_output, index=False)
    logger.info(f"Wrote combined manifest with split column: {combined_output}")


if __name__ == "__main__":
    main()
