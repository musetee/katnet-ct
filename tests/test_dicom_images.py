"""Regression tests for the legacy CT reader's pixel and header conventions."""

import numpy as np
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from KatNet.dataset.read_img import read_dicom_img, read_dicom_img_geometry
from KatNet.dataset.read_proj import read_proj_slice, read_projections


def write_series(folder, words, representation, bits_stored=16):
    """Write the same 2 x 3 pixel payload with different per-slice rescaling."""
    for z, (slope, intercept) in enumerate(((1, 0), (0.5, -1024))):
        path = folder / f"slice{z}.dcm"
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(str(path), {}, file_meta=meta, preamble=bytes(128))
        ds.SOPClassUID = meta.MediaStorageSOPClassUID
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.Rows, ds.Columns = 2, 3
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, bits_stored, bits_stored - 1
        ds.PixelRepresentation = representation
        ds.ImagePositionPatient = [0, 0, z]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing = [1, 1]
        ds.SliceThickness = 1
        ds.SmallestImagePixelValue = -(1 << (bits_stored - 1)) if representation else 0
        ds.LargestImagePixelValue = (1 << (bits_stored - representation)) - 1
        ds.WindowCenter, ds.WindowWidth = 0, 400
        ds.TableHeight = 0
        ds.RescaleSlope, ds.RescaleIntercept = slope, intercept
        ds.PixelData = np.asarray(words, dtype="<u2").tobytes()
        ds.save_as(path)


WORDS = [65535, 32768, 0, 1, 32767, 1024]


@pytest.mark.parametrize(
    "representation, bits_stored, words, expected",
    [
        (1, 16, WORDS, [-1, -32768, 0, 1, 32767, 1024]),
        (0, 16, WORDS, WORDS),
        (1, 12, [4095, 2048, 0, 1, 2047, 1024], [-1, -2048, 0, 1, 2047, 1024]),
    ],
    ids=["signed", "unsigned", "signed-12-in-16"],
)
def test_ct_image_stored_values_and_hu(tmp_path, representation, bits_stored, words, expected):
    write_series(tmp_path, words, representation, bits_stored)
    images, _ = read_dicom_img(0, 2, str(tmp_path))

    stored = np.asarray(expected, dtype=np.float32).reshape(2, 3).T
    assert images.dtype == np.float32
    np.testing.assert_array_equal(images[0], stored)
    np.testing.assert_array_equal(images[1], stored * 0.5 - 1024)


def test_projection_readers_preserve_unsigned_words(tmp_path):
    write_series(tmp_path, WORDS, representation=0)
    folder = str(tmp_path)
    stored = np.asarray(WORDS, dtype=np.float32).reshape(2, 3).T
    expected = np.stack([stored, stored * 0.5 - 1024])
    _, projections = read_projections(folder, slice(None))
    np.testing.assert_array_equal(projections, expected)
    np.testing.assert_array_equal(read_proj_slice(folder, slice(None)), expected)


@pytest.mark.parametrize("headers_only", [False, True], ids=["pixels", "headers"])
def test_image_parser_reports_first_slice_rescale_tags(tmp_path, headers_only):
    write_series(tmp_path, WORDS, representation=1)
    if headers_only:
        parser = read_dicom_img_geometry(0, 2, str(tmp_path))
    else:
        _, parser = read_dicom_img(0, 2, str(tmp_path))
    assert parser.Rescale_Slope == 1
    assert parser.Rescale_Intercept == 0
