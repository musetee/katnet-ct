"""Synthetic example using a linear Fourier filter in place of a CT scan."""
import torch

from .evaluation import cohort_table, paired_mae, patient_mae, select_validation, two_point_calibration
from .windows import circular_fov_mask, family_window, fit_candidates


def demo():
    generator = torch.Generator().manual_seed(7)
    mask = circular_fov_mask(17, 17, 17)

    def sample():
        image = torch.randn(2, 17, 17, generator=generator) * 100

        def reconstruct(window):
            spectrum = torch.fft.fft(image + 1000)
            return torch.fft.ifft(spectrum * window(17)).real - 1000

        return reconstruct, reconstruct(family_window("blackman", 0.7))

    train, target = sample()
    candidates = fit_candidates(train, target, mask)
    rows = []
    for _ in range(2):
        validation, ref = sample()
        rows.append([patient_mae(validation(family_window(name, candidates[name])), ref, mask)
                     for name in ("blackman", "nuttall", "cosine")])
    print("Fitted parameters", candidates)
    print("Validation choice", select_validation(rows))
    print("Illustrative paired MAE", paired_mae([[2, 3], [4, 3], [2, 4]]))
    print(cohort_table([[i, i + 1, i + 2, i, 11 - i] for i in range(1, 11)]))
    print("Two-point fit", two_point_calibration({("example", 1.0): [[0, 2], [-1000, 0]]}))


if __name__ == "__main__":
    torch.set_num_threads(2)
    demo()
