# Selecting reconstruction slices

Use ImageJ-style 1-based inclusive numbering in defaults or individual cases:

    defaults:
      methods: [katsevich, fdk, rebin]
      output_dir: outputs/selected_recon
      slice_range: [51, 178]
    cases:
      - case_name: L067
        proj_folder: 'data\L067\projections'
        img_folder: 'data\L067\images'
        dicom_subfolder: L067/fd
      - case_name: L096
        proj_folder: 'data\L096\projections'
        img_folder: 'data\L096\images'
        dicom_subfolder: L096/fd
        slice_range: [1, 100]

[51, 178] reconstructs 128 slices; [51, 51] reconstructs one. A case overrides
defaults; null selects the whole volume. Omitting the setting also uses the
whole volume. Bounds refer to the loaded reconstruction grid (after any
read_img_number restriction); invalid or out-of-bounds ranges raise errors.

All three methods use the selected original z coordinates; projection data is
not cropped. Each method's report folder includes slice_selection.json with original
1-based slice numbers and z coordinates in mm. Existing TIFF/DICOM writing is
unchanged; the JSON explicitly records the physical positions for this subset.
Resume checks look in the report folder first, with read-only fallback to the
old reconstruction-folder location. Existing files are not automatically moved.

Use a new output_dir or dicom_subfolder when changing a range. Existing outputs
with a different or unknown selection are not reused or overwritten, even with
force_reconstruct, to prevent mixing DICOM slices from different ranges.
Precomputed rebinned_sinogram inputs must contain the full original volume;
the selected range is applied along their z dimension after orientation.
