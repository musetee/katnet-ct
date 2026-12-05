"""ImageJ-style inclusive, 1-based ranges converted to internal Python bounds."""


def validate_slice_range(case):
    if "slice_range" not in case:
        return
    bounds = case["slice_range"]
    if (not isinstance(bounds, list) or len(bounds) != 2
            or any(type(v) is not int for v in bounds)
            or bounds[0] < 1 or bounds[1] < bounds[0]):
        raise ValueError("slice_range must be [first, last] with integers 1 <= first <= last (both included, ImageJ numbering)")
    if "slice_indices" in case:
        raise ValueError("Use either slice_range or slice_indices, not both")


def slice_bounds(case, total_slices):
    validate_slice_range(case)
    if "slice_range" not in case:
        return 0, total_slices
    first, stop = case["slice_range"]
    if stop > total_slices:
        raise ValueError(f"{case.get('patient_id')}: slice_range stop {stop} exceeds {total_slices} slices")
    return first - 1, stop


def training_slice_start(start, stop, chunk_size, resume_z_start=0):
    # Zero is the existing sentinel for a fresh patient/epoch.
    position = resume_z_start if resume_z_start else start
    if not start <= position < stop or (position - start) % chunk_size:
        raise ValueError(f"Checkpoint resume_z_start {position} is invalid for slice_range [{start}, {stop}) and z_chunk_size={chunk_size}")
    return position
