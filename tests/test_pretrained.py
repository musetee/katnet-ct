"""Test compact inference parameters independently of the training checkpoint."""
import json

import pytest
import torch

import pretrained.liver_b30f as liver


def test_filter_json(tmp_path):
    path = tmp_path / "example.json"
    values = torch.linspace(-1, 1, 32)
    data = dict(raw_freq_knots=values.tolist(), max_gain_change=0.5,
                initial_filter_name="none", preserve_low_frequency_knots=0,
                adaptation_strength=0.75)
    path.write_text(json.dumps(data))
    model = liver.load_window(path)
    assert not model.training and not model.raw_freq_knots.requires_grad
    torch.testing.assert_close(model(62)[:32], 1 + 0.375 * values.tanh())
    for invalid in [[], [0.0] * 31, [float("nan")] * 32, [False] * 32]:
        path.write_text(json.dumps(dict(data, raw_freq_knots=invalid)))
        with pytest.raises(ValueError):
            liver.load_window(path)
