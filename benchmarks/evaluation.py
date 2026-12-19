"""Image metrics, validation selection and paired inference."""
import numpy as np
import torch


def two_point_calibration(regions):
    """Map (method, pitch) to (slope, intercept) using two phantom region means."""
    result = {}
    for key, values in regions.items():
        means = np.asarray(values, dtype=float)
        if means.shape != (2, 2) or not np.isfinite(means).all():
            raise ValueError("expected two reconstructed and two reference means")
        (air, uniform), (ref_air, ref_uniform) = means
        if uniform == air:
            raise ValueError("indistinguishable calibration regions")
        slope = (ref_uniform - ref_air) / (uniform - air)
        result[key] = slope, ref_air - slope * air
    return result


def patient_mae(pred, target, mask):
    """One patient's all-slice MAE with a common circular mask."""
    if pred.ndim != 3 or pred.shape != target.shape or mask.shape != pred.shape[-2:]:
        raise ValueError("expected matching slice stacks and a 2D mask")
    if not torch.isfinite(pred).all() or not torch.isfinite(target).all() or not mask.any():
        raise ValueError("invalid data")
    diff = pred.double().clamp(-1000, 2000) - target.double().clamp(-1000, 2000)
    return float(diff[:, mask.bool()].abs().mean())


def _matrix(rows, columns):
    matrix = np.asarray(rows, dtype=float)
    if (matrix.ndim != 2 or matrix.shape[1] != columns or not len(matrix)
            or not np.isfinite(matrix).all() or (matrix < 0).any()):
        raise ValueError("provide a complete row of finite MAEs per patient")
    return matrix


def select_validation(rows):
    """Each validation patient contributes one row in Blackman, Nuttall, cosine order."""
    scores = _matrix(rows, 3).mean(axis=0)
    rounded = [round(float(x), 3) for x in scores]
    if rounded.count(min(rounded)) != 1:
        raise ValueError("validation tie at 0.001 HU")
    return ("blackman", "nuttall", "cosine")[rounded.index(min(rounded))]


def paired_mae(rows):
    """Rows are test patients in fixed order with learned and conventional MAE."""
    pairs = _matrix(rows, 2)
    n = len(pairs)
    if n < 2:
        raise ValueError("at least two patients required")
    d = pairs[:, 0] - pairs[:, 1]
    rng = np.random.default_rng(42)
    boot = d[rng.integers(0, n, size=(10000, n))].mean(axis=1)
    return float(d.mean()), tuple(np.percentile(boot, [2.5, 97.5]).tolist())


def _sign_flip(d):
    """Enumerate sign patterns in bounded blocks, including floating-point ties."""
    n = len(d)
    threshold = abs(d.mean()) - 1e-12 * max(1.0, abs(d).max())
    count = 0
    for start in range(0, 1 << n, 4096):
        indices = np.arange(start, min(start + 4096, 1 << n))
        signs = 1.0 - 2.0 * ((indices[:, None] >> np.arange(n)) & 1)
        count += np.count_nonzero(abs(signs @ d) / n >= threshold)
    return count / (1 << n)


def cohort_table(rows):
    """Markdown summary of aligned patient MAEs in the column order below."""
    names = ("Learned", "Validation-selected", "Unit", "Library Blackman", "Library Nuttall")
    data = _matrix(rows, len(names))
    n = len(data)
    if not 2 <= n <= 20:
        raise ValueError("exact comparison requires 2 to 20 patients")
    delta = data[:, :1] - data
    raw = {j: _sign_flip(delta[:, j]) for j in (2, 3, 4)}
    adjusted = {}
    running = 0.0
    for rank, j in enumerate(sorted(raw, key=raw.get)):
        running = max(running, min(1.0, (3 - rank) * raw[j]))
        adjusted[j] = running
    _, (lo, hi) = paired_mae(data[:, :2])
    lines = [f"Patient MAE in HU (n = {n}). Differences are learned minus comparator.",
             "", "| Method | Mean ± SD | Difference | Primary 95% CI | Learned wins/losses/ties | p | Holm p |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for j, name in enumerate(names):
        x, d = data[:, j], delta[:, j]
        counts = f"{(d < 0).sum()}/{(d > 0).sum()}/{(d == 0).sum()}" if j else "—"
        diff = f"{d.mean():.3f}" if j else "—"
        ci = f"[{lo:.3f}, {hi:.3f}]" if j == 1 else "—"
        tests = f"{raw[j]:.6g} | {adjusted[j]:.6g}" if j in raw else "— | —"
        lines.append(f"| {name} | {x.mean():.3f} ± {x.std(ddof=1):.3f} | {diff} | {ci} | {counts} | {tests} |")
    return "\n".join(lines)
