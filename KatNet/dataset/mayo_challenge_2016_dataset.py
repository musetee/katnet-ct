"""
Recursively find and extract all compressed files under a root directory.
Handles nested archives (archives inside archives).
Skips subdirectories that contain no compressed files.

Supported formats: .zip, .tar, .tar.gz, .tgz, .tar.bz2, .tbz2, .gz (single file), .bz2 (single file)
"""

import pdb
import zipfile
import tarfile
import gzip
import bz2
import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from tqdm import tqdm

from KatNet.logging_utils import (
    add_logging_arguments,
    configure_logging_from_args,
    is_console_logging_enabled,
)


logger = logging.getLogger(__spec__.name if __spec__ is not None else __name__)

ARCHIVE_EXTENSIONS = {'.zip', '.tar', '.gz', '.tgz', '.bz2', '.tbz2'}
CHUNK = 1024 * 1024  # 1 MB read chunks for gz/bz2 single-file extraction


@dataclass(frozen=True)
class MayoChallenge2016Case:
    patient_id: str
    projection_full_dose: Path | None
    projection_quarter_dose: Path | None
    image_full_dose: Path | None
    image_quarter_dose: Path | None


def discover_mayo_challenge_2016_cases(
    data_root: str | Path,
    *,
    split: str = "train",
) -> list[MayoChallenge2016Case]:
    """Discover the official projection/image folders for each patient."""
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    root = Path(data_root).expanduser()
    projection_root = root / (
        "Training_Projection_Data" if split == "train"
        else "Testing_Projection_Data"
    )
    image_root = root / (
        "Training_Image_Data" if split == "train" else "Testing_Image_Data"
    )
    if not projection_root.is_dir():
        raise FileNotFoundError(
            f"Mayo Challenge projection root does not exist: {projection_root}"
        )
    cases = []
    for patient_root in sorted(path for path in projection_root.iterdir() if path.is_dir()):
        patient = patient_root.name
        image_full = image_quarter = None
        if image_root.is_dir():
            for kernel in sorted(path for path in image_root.iterdir() if path.is_dir()):
                full = kernel / "full_1mm" / patient / "full_1mm" if split == "train" else kernel / patient / "full_1mm"
                quarter = kernel / "quarter_1mm" / patient / "quarter_1mm" if split == "train" else kernel / patient / "quarter_1mm"
                image_full = full if image_full is None and full.is_dir() else image_full
                image_quarter = (
                    quarter
                    if image_quarter is None and quarter.is_dir()
                    else image_quarter
                )
        full_projection = patient_root / "DICOM-CT-PD_FD"
        quarter_projection = patient_root / "DICOM-CT-PD_QD"
        cases.append(MayoChallenge2016Case(
            patient_id=patient,
            projection_full_dose=(
                full_projection if full_projection.is_dir() else None
            ),
            projection_quarter_dose=(
                quarter_projection if quarter_projection.is_dir() else None
            ),
            image_full_dose=image_full,
            image_quarter_dose=image_quarter,
        ))
    return cases


def is_archive(path: Path) -> bool:
    name = path.name.lower()
    if name.endswith('.tar.gz') or name.endswith('.tar.bz2'):
        return True
    return path.suffix.lower() in ARCHIVE_EXTENSIONS


def find_archives(directory: Path) -> list[Path]:
    return [p for p in directory.iterdir() if p.is_file() and is_archive(p)]


def count_all_archives(root: Path) -> int:
    return sum(1 for p in root.rglob('*') if p.is_file() and is_archive(p))


def extract_zip(archive: Path, dest: Path, outer_bar: tqdm):
    with zipfile.ZipFile(archive, 'r') as zf:
        members = zf.infolist()
        total_bytes = sum(m.file_size for m in members)
        inner = tqdm(
            total=total_bytes, unit='B', unit_scale=True, unit_divisor=1024,
            desc=f"  {archive.name}", leave=False,
            disable=not is_console_logging_enabled("INFO"),
        )
        for member in members:
            zf.extract(member, dest)
            inner.update(member.file_size)
        inner.close()
    outer_bar.set_postfix_str(archive.name)


def extract_tar(archive: Path, dest: Path, outer_bar: tqdm):
    with tarfile.open(archive, 'r:*') as tf:
        members = tf.getmembers()
        total_bytes = sum(m.size for m in members)
        inner = tqdm(
            total=total_bytes, unit='B', unit_scale=True, unit_divisor=1024,
            desc=f"  {archive.name}", leave=False,
            disable=not is_console_logging_enabled("INFO"),
        )
        for member in members:
            tf.extract(member, dest, set_attrs=False)
            inner.update(member.size)
        inner.close()
    outer_bar.set_postfix_str(archive.name)


def extract_gz_single(archive: Path, dest: Path, outer_bar: tqdm):
    out_path = dest / archive.stem
    total_bytes = archive.stat().st_size
    inner = tqdm(
        total=total_bytes, unit='B', unit_scale=True, unit_divisor=1024,
        desc=f"  {archive.name}", leave=False,
        disable=not is_console_logging_enabled("INFO"),
    )
    with gzip.open(archive, 'rb') as f_in, open(out_path, 'wb') as f_out:
        while chunk := f_in.read(CHUNK):
            f_out.write(chunk)
            inner.update(len(chunk))
    inner.close()
    outer_bar.set_postfix_str(archive.name)


def extract_bz2_single(archive: Path, dest: Path, outer_bar: tqdm):
    out_path = dest / archive.stem
    total_bytes = archive.stat().st_size
    inner = tqdm(
        total=total_bytes, unit='B', unit_scale=True, unit_divisor=1024,
        desc=f"  {archive.name}", leave=False,
        disable=not is_console_logging_enabled("INFO"),
    )
    with bz2.open(archive, 'rb') as f_in, open(out_path, 'wb') as f_out:
        while chunk := f_in.read(CHUNK):
            f_out.write(chunk)
            inner.update(len(chunk))
    inner.close()
    outer_bar.set_postfix_str(archive.name)


def extract(archive: Path, dest: Path, outer_bar: tqdm):
    name = archive.name.lower()
    outer_bar.set_description(str(archive))
    try:
        if name.endswith('.zip'):
            extract_zip(archive, dest, outer_bar)
        elif name.endswith(('.tar.gz', '.tgz', '.tar.bz2', '.tbz2', '.tar')):
            extract_tar(archive, dest, outer_bar)
        elif name.endswith('.gz'):
            extract_gz_single(archive, dest, outer_bar)
        elif name.endswith('.bz2'):
            extract_bz2_single(archive, dest, outer_bar)
        else:
            logger.warning("Skipping unrecognised archive format: %s", archive)
            return False
    except Exception as e:
        logger.exception("Failed to extract %s: %s", archive, e)
        return False
    return True


def process_directory(directory: Path, delete_after_extract: bool, outer_bar: tqdm):
    """
    Extract all archives in `directory`, re-scan after each round to catch
    archives that were nested inside a just-extracted archive. Already-processed
    archives are tracked so they are never extracted twice.
    """
    extracted: set[Path] = set()
    changed = True
    while changed:
        changed = False
        for archive in find_archives(directory):
            if archive in extracted:
                continue
            ok = extract(archive, directory, outer_bar)
            outer_bar.update(1)
            extracted.add(archive)
            if ok:
                if delete_after_extract:
                    archive.unlink()
                    extracted.discard(archive)
                changed = True  # re-scan: newly extracted files may contain more archives

    for sub in sorted(directory.iterdir()):
        if sub.is_dir():
            process_directory(sub, delete_after_extract, outer_bar)


def main():
    parser = argparse.ArgumentParser(
        description="Recursively extract all compressed files under a root directory."
    )
    parser.add_argument("root", help="Root directory containing the dataset")
    parser.add_argument(
        "--delete", action="store_true",
        help="Delete archive files after successful extraction"
    )
    add_logging_arguments(parser)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    log_path = configure_logging_from_args(
        args,
        default_log_file=root.parent / f"{root.name}-katnet-extract.log",
    )
    if log_path is not None:
        logger.info("Diagnostic log: %s", log_path)
    if not root.is_dir():
        logger.error("%s is not a directory", root)
        return

    logger.info("Scanning for archives in: %s", root)
    total = count_all_archives(root)
    logger.info(
        "Found %d archive(s) to extract (may grow as nested archives are unpacked)",
        total,
    )

    with tqdm(
        total=total,
        unit='archive',
        desc="Overall progress",
        disable=not is_console_logging_enabled("INFO"),
    ) as outer_bar:
        process_directory(root, args.delete, outer_bar)

    logger.info("Done")


if __name__ == "__main__":
    main()
    # python -m KatNet.dataset.mayo_challenge_2016_dataset data\mayo_challenge --delete
