"""Epoch means of the recorded training objective (equal weight per step)."""
import csv
import math
from pathlib import Path


def summarize_epochs(history):
    grouped = {}
    for index, record in enumerate(history):
        if record.get("split", "training") != "training" or "loss" not in record:
            continue
        epoch = int(record["epoch"])
        if epoch <= 0:
            continue
        loss = float(record["loss"])
        if not math.isfinite(loss):
            raise ValueError(f"Non-finite training loss in epoch {epoch}")
        # A resumed history may repeat a step; retain its latest record.
        key = ("step", record["global_step"]) if record.get("global_step") is not None else ("row", index)
        grouped.setdefault(epoch, {})[key] = loss
    return [
        dict(epoch=epoch, step_count=len(values),
             training_loss=math.fsum(values.values()) / len(values))
        for epoch, values in sorted(grouped.items())
    ]


def save_epoch_loss_curve(history, output_dir):
    """Refresh the curve; an unfinished epoch uses its recorded steps so far."""
    rows = summarize_epochs(history)
    if not rows:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "training_loss_epochs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "step_count", "training_loss"])
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot([row["epoch"] for row in rows], [row["training_loss"] for row in rows],
            marker="o", label="Training loss")
    ax.set(xlabel="Epoch", ylabel="Loss")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    try:
        fig.savefig(output_dir / "training_loss_epochs.png", dpi=300)
        fig.savefig(output_dir / "training_loss_epochs.pdf")
    finally:
        plt.close(fig)
