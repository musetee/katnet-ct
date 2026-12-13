"""CLI shim delegating ``python -m KatNet.dataset.scanner_cards`` to ``dicom_ct_pd``."""

from KatNet._dicom_ct_pd import ensure_dicom_ct_pd_importable

ensure_dicom_ct_pd_importable()

from dicom_ct_pd.scanner_cards.__main__ import main  # noqa: E402


if __name__ == "__main__":
    main()
