"""Validation cadence independent of early-stopping activation."""
def normalize_schedule(args):
    unit = getattr(args, "validation_unit", None)
    if unit is None:
        unit = args.early_stop_unit
    unit = str(unit).strip().lower()
    interval = getattr(args, "validation_interval", None)
    if interval is None:
        interval = args.validation_step_interval if unit == "step" else args.diagnostic_interval
    if unit not in ("step", "epoch"):
        raise ValueError("training.validation_unit must be step or epoch")
    if type(interval) is not int or interval <= 0:
        raise ValueError("training.validation_interval must be a positive integer")
    args.validation_unit, args.validation_interval = unit, interval
    # Compatibility fields for older checkpoints and history consumers.
    args.early_stop_unit = unit
    args.validation_step_interval = interval if unit == "step" else args.validation_step_interval


def validation_due(args, *, unit, value):
    return bool(args.validation_cases) and args.validation_unit == unit and value > 0 and value % args.validation_interval == 0


def end_epoch_validation_due(args, epoch, step, history, final=False):
    if not args.validation_cases:
        return False
    already_done = any(r.get("split") == "validation" and r.get("global_step") == step for r in history)
    return not already_done and (final or validation_due(args, unit="epoch", value=epoch))


def validation_state(history, args):
    best, checks, best_epoch, best_step = float("inf"), 0, None, None
    for row in history:
        if row.get("split") != "validation":
            continue
        if float(row["loss"]) < best - args.early_stop_min_delta:
            best, checks = float(row["loss"]), 0
            best_epoch, best_step = row["epoch"], row.get("global_step")
        else:
            checks += 1
        if (row.get("global_step") or 0) < args.early_stop_min_steps:
            checks = 0
    return best, checks, best_epoch, best_step
