import pytest
import torch

from benchmarks.example import demo
from benchmarks.evaluation import paired_mae, patient_mae, select_validation, two_point_calibration
from benchmarks.windows import family_window


def test_synthetic_selection(capsys):
    demo()
    assert "Validation choice blackman" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["blackman", "nuttall"])
def test_cutoff(name):
    w = family_window(name, 0.5)(17)
    assert w[0].item() == pytest.approx(1)
    assert torch.allclose(w[1:], w[1:].flip(0))
    assert not w[5:13].any()


def test_selection():
    with pytest.raises(ValueError, match="tie"):
        select_validation([[1, 1.0001, 3]])
    assert select_validation([[1, 3, 2], [4, 1, 1]]) == "cosine"


def test_pairing():
    assert paired_mae([[0, 1], [1, 2]]) == (-1, (-1, -1))
    with pytest.raises(ValueError):
        paired_mae([[1, 2], [3, float("nan")]])
    t = torch.tensor([[[5000., -2000.]], [[0., 0.]]])
    assert patient_mae(t, torch.zeros_like(t), torch.tensor([[True, False]])) == 1000


def test_calibration():
    regions = {("A", 1): [[1, 3], [-1000, 0]], ("A", 2): [[0, 1], [-1000, 0]]}
    assert two_point_calibration(regions) == {("A", 1): (500, -1500), ("A", 2): (1000, -1000)}
    with pytest.raises(ValueError):
        two_point_calibration({("A", 1): [[1, 1], [-1000, 0]]})


def test_summary_statistics():
    from benchmarks.evaluation import cohort_table
    table = cohort_table([[i, i + 1, i + 2, i, 11 - i] for i in range(1, 11)])
    assert "5.500 ± 3.028" in table
    assert "[-1.000, -1.000] | 10/0/0 | — | —" in table
    assert "10/0/0 | 0.00195312 | 0.00585938" in table
    assert "0/0/10 | 1 | 1" in table
    assert "5/5/0 | 1 | 1" in table
    with pytest.raises(ValueError, match="20"):
        cohort_table([[1] * 5] * 21)


@pytest.mark.parametrize("n", [16, 17])
@pytest.mark.parametrize("name,coeffs", [
    ("blackman", [0.42, 0.5, 0.08]),
    ("nuttall", [0.355768, 0.487396, 0.144232, 0.012604]),
    ("cosine", [0.2, 0.3, -0.5]),
])
def test_window_order(n, name, coeffs):
    x = torch.linspace(-1, 1, n, dtype=torch.float64)
    cutoff = 1 if name == "cosine" else 0.75
    expected = sum(a * torch.cos(k * torch.pi * x / cutoff) for k, a in enumerate(coeffs))
    expected[x.abs() > cutoff] = 0
    actual = family_window(name, coeffs if name == "cosine" else cutoff)(n, dtype=x.dtype)
    torch.testing.assert_close(torch.fft.fftshift(actual), expected)
