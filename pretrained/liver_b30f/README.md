# Load a 32-knot CF4 filter

The study weights and response samples are not distributed. This example creates a synthetic unit window for testing. For inference, replace the example values with the raw parameters and settings from your own training run.

```python
import json
from pathlib import Path
from pretrained.liver_b30f import load_window

settings = dict(raw_freq_knots=[0.0] * 32, initial_filter_name="none",
                max_gain_change=0.5, preserve_low_frequency_knots=0,
                adaptation_strength=1.0)
path = Path("example_window.json")
path.write_text(json.dumps(settings), encoding="utf-8")
window = load_window(path)
gains = window(2048)
```

The raw parameters run from DC to Nyquist and are transformed before interpolation. Pass the frozen module as `learnable_hilbert_window` to the CF4 filtering pipeline.
