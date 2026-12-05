"""Optional validation-driven scheduler and checkpoint integration."""
import logging
import csv
from pathlib import Path

from torch.optim.lr_scheduler import ReduceLROnPlateau

logger = logging.getLogger(__name__)


def scheduler_patience(args):
    patience = getattr(args, "lr_scheduler_patience", 5)
    if type(patience) is not int or patience < 0:
        raise ValueError("training.lr_scheduler_patience must be a nonnegative integer")
    return patience


def attach_scheduler(optimizer, args, checkpoint=None):
    if not getattr(args, "lr_scheduler_enabled", False):
        return
    patience = scheduler_patience(args)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=patience,
        threshold=1e-4, threshold_mode="abs", min_lr=1e-4,
    )
    state = checkpoint.get("scheduler_state_dict") if checkpoint and args.resume_from else None
    if state is not None:
        scheduler.load_state_dict(state)
        if scheduler.patience != patience:
            logger.warning("Overriding checkpoint scheduler patience %d with YAML value %d; retaining validation counters and optimizer LR", scheduler.patience, patience)
        scheduler.patience = patience
        logger.info("Restored ReduceLROnPlateau state; optimizer LR=%s", learning_rates(optimizer))
    else:
        logger.info("New ReduceLROnPlateau: validation counters start fresh; optimizer LR=%s", learning_rates(optimizer))
    logger.info("ReduceLROnPlateau patience=%d validation checks (reduce after %d non-improving checks)", patience, patience + 1)
    optimizer._validation_scheduler = scheduler


def learning_rates(optimizer):
    return {group.get("name", str(i)): float(group["lr"])
            for i, group in enumerate(optimizer.param_groups)}


def step_scheduler(optimizer, record):
    before = learning_rates(optimizer)
    scheduler = getattr(optimizer, "_validation_scheduler", None)
    if scheduler is not None:
        scheduler.step(float(record["loss"]))
    after = learning_rates(optimizer)
    reduced = any(after[name] < value for name, value in before.items())
    record.update(learning_rates_before=before, learning_rates=after, lr_reduced=reduced)
    logger.info("Validation step=%s loss=%.8g LR=%s", record.get("global_step"), record["loss"], after)
    if reduced:
        logger.info("ReduceLROnPlateau reduced learning rate: %s -> %s", before, after)


def save_learning_rate_history(history, output_dir):
    """Rebuild the CSV from checkpoint history so resumed runs do not duplicate rows."""
    path = Path(output_dir) / "learning_rate_history.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["epoch", "global_step", "validation_loss", "parameter_group",
              "lr_before", "lr_after", "lr_reduced"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in history:
            if record.get("split") != "validation":
                continue
            before = record.get("learning_rates_before", {})
            for name, value in record.get("learning_rates", {}).items():
                previous = before.get(name)
                writer.writerow(dict(
                    epoch=record.get("epoch"), global_step=record.get("global_step"),
                    validation_loss=record["loss"], parameter_group=name,
                    lr_before=previous, lr_after=value,
                    lr_reduced=(value < previous) if previous is not None else "",
                ))
    logger.info("Learning-rate history saved to %s", path.resolve())


def optimizer_signature_matches(saved, current):
    # LR is mutable runtime state, not an optimizer structural setting.
    def without_lr(signature):
        if signature is None:
            return None
        return {**signature, "groups": [
            {key: value for key, value in group.items() if key != "lr"}
            for group in signature["groups"]]}
    return without_lr(saved) == without_lr(current)
