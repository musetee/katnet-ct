"""Draw fixed CF4 windows as interactive HTML or static PNG/PDF.

python -m KatNet.train.plot_window --output outputs/katnet/analysis/frequency_windows.html
python -m KatNet.train.plot_window --groups all --output outputs/katnet/analysis/all_windows.html
python -m KatNet.train.plot_window --groups low-pass --output outputs/katnet/analysis/low_pass_windows.html
Click a legend entry to toggle it; double-click to isolate one curve.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib").setLevel(logging.WARNING)
import matplotlib.pyplot as plt
from KatNet.layers.frequency_windows import _build_frequency_window
import torch

LOW_PASS_WINDOWS = (
    "none", "hann", "hamming", 
    "shepp-logan", "tukey", "lanczos",  
    "nuttall",  "flat-top", "blackman", 
    "low-pass-step-01-gain-01", "low-pass-step-02-gain-01",
    # "triangular", "gaussian",  
    # "bartlett-hann",  "cosine", 
    # "blackman-harris", "blackman-nuttall",
    # "kaiser", "parzen",
)
HIGH_PASS_WINDOWS = (
    "high-pass-hann-03", "high-pass-hann-05", "high-pass-hann-07",
    "high-pass-cosine-03", "high-pass-cosine-05", "high-pass-cosine-07",
)
BAND_PASS_WINDOWS = (
    "band-pass-hann-03", "band-pass-hann-05", "band-pass-hann-07", 
    "band-pass-cosine-03", "band-pass-cosine-05", "band-pass-cosine-07",
)
HIGH_PASS_STEP_WINDOWS = (
    "high-pass-step-05-gain-04", "high-pass-step-05-gain-05", "high-pass-step-05-gain-06", 
    "high-pass-step-05-gain-07", "high-pass-step-05-gain-08", "high-pass-step-05-gain-09",
)
LOW_PASS_STEP_WINDOWS = (
    "low-pass-step-01-gain-05", "low-pass-step-03-gain-05", "low-pass-step-05-gain-05", 
    "low-pass-step-07-gain-05", "low-pass-step-09-gain-05", 
)

WINDOW_GROUPS = {
    "low-pass": LOW_PASS_WINDOWS,
    "band-pass": BAND_PASS_WINDOWS,
    "high-pass": HIGH_PASS_WINDOWS,
    "high-pass-step": HIGH_PASS_STEP_WINDOWS,
    "low-pass-step": LOW_PASS_STEP_WINDOWS,
}


def _draw_group(axis, names: tuple[str, ...], frequency: torch.Tensor, title: str) -> None:
    for name in names:
        window = _build_frequency_window(
            name, 2048, dtype=torch.float32, device=torch.device("cpu"),
        )
        axis.plot(frequency.numpy(), window[:1025].numpy(), linewidth=1.6, label=name)
    axis.set_title(title)
    axis.set_xlabel("Normalized absolute frequency (Nyquist = 1)")
    axis.set_ylabel("Window gain")
    axis.set_xlim(0.0, 1.0)
    axis.grid(True, alpha=0.25)
    axis.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.18),
        ncol=min(4, len(names)), fontsize=8, frameon=False, handlelength=2.4,
    )





def build_interactive_figure(groups=("low-pass",)):
    import plotly.graph_objects as go
    from plotly.colors import qualitative
    figure = go.Figure()
    frequency = torch.linspace(0.0, 1.0, 1025).tolist()
    selected = list(WINDOW_GROUPS) if "all" in groups else list(dict.fromkeys(groups))
    if not selected or any(group not in WINDOW_GROUPS for group in selected):
        raise ValueError("Select valid window groups")
    for group in selected:
        for name in WINDOW_GROUPS[group]:
            index = len(figure.data)
            values = _build_frequency_window(
                name, 2048, dtype=torch.float32, device=torch.device("cpu")
            )[:1025].tolist()
            figure.add_trace(go.Scatter(
                x=frequency, y=values, mode="lines", name=name,
                legendgroup=group, legendgrouptitle_text=group,
                line=dict(width=2, color=qualitative.Dark24[index % 24],
                          dash=("solid", "dash", "dot")[index // 24 % 3]),
                hovertemplate=(
                    f"<b>{name}</b><br>Normalized frequency: %{{x:.4f}}"
                    "<br>Window gain: %{y:.6f}<extra></extra>"
                ),
            ))
    figure.update_layout(
        title="CF4 Frequency Window Functions",
        template="plotly_white", height=750,
        xaxis=dict(title="Normalized absolute frequency (Nyquist = 1)", range=[0, 1]),
        yaxis=dict(title="Window gain"),
        hovermode="closest", dragmode="zoom",
        legend=dict(x=1.02, y=1, groupclick="toggleitem",
                    itemclick="toggle", itemdoubleclick="toggleothers",
                    title_text="Click: toggle · Double-click: isolate"),
        margin=dict(t=110, b=70),
        updatemenus=[dict(type="buttons", direction="right", x=0, y=1.13,
                         buttons=[
                             dict(label="Show all", method="restyle", args=[{"visible": True}]),
                             dict(label="Hide all", method="restyle", args=[{"visible": "legendonly"}]),
                         ])],
    )
    return figure


def draw_windows(output: str | Path, dpi: int = 300, groups=("low-pass",)) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() in (".html", ".htm"):
        figure = build_interactive_figure(groups)
        figure.write_html(
            str(output), include_plotlyjs=True, full_html=True,
            config=dict(scrollZoom=True, displaylogo=False, responsive=True,
                        toImageButtonOptions=dict(format="png", scale=3)),
            auto_open=False,
        )
        print(f"Saved interactive frequency windows: {output.resolve()}", flush=True)
        return output
    frequency = torch.linspace(0.0, 1.0, 1025)
    # figure, axes = plt.subplots(5, 1, figsize=(14, 30))
    # _draw_group(axes[0], LOW_PASS_WINDOWS, frequency, "Low-pass and identity windows")
    # _draw_group(axes[1], BAND_PASS_WINDOWS, frequency, "Band-pass windows")
    # _draw_group(axes[2], HIGH_PASS_WINDOWS, frequency, "High-pass windows")
    # _draw_group(axes[3], HIGH_PASS_STEP_WINDOWS, frequency, "High-pass step windows")
    # _draw_group(axes[4], LOW_PASS_STEP_WINDOWS, frequency, "Low-pass step windows")

    figure, axes = plt.subplots(1, 1, figsize=(14, 10))
    selected = list(WINDOW_GROUPS) if "all" in groups else list(dict.fromkeys(groups))
    names = tuple(name for group in selected for name in WINDOW_GROUPS[group])
    _draw_group(axes, names, frequency, "Selected frequency windows")

    figure.suptitle("CF4 Frequency Window Functions", fontsize=15)
    figure.subplots_adjust(top=0.93, bottom=0.12, hspace=0.72)
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved frequency-window figure: {output}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/katnet/analysis/frequency_windows.html")
    parser.add_argument("--groups", nargs="+", default=["low-pass"],
                        choices=["all", *WINDOW_GROUPS],
                        help="Window families to show (default: low-pass)")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    if args.dpi <= 0:
        raise ValueError("dpi must be positive")
    draw_windows(args.output, args.dpi, args.groups)


if __name__ == "__main__":
    main()
