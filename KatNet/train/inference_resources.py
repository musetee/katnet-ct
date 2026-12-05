"""Per-case reconstruction-only timing and PyTorch CUDA peak reports."""
from contextlib import contextmanager
from datetime import datetime
import logging
from pathlib import Path
from time import perf_counter

import torch

logger = logging.getLogger(__name__)


class InferenceResources:
    def __init__(self, directory, device, metadata):
        self.directory = Path(directory)
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.metadata = dict(metadata)
        self.stages = {}
        self.baseline = {}
        self.peaks = {}
        if self.cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            for kind in ("allocated", "reserved"):
                value = getattr(torch.cuda, "memory_" + kind)(self.device)
                self.baseline[kind] = value
                self.peaks[kind] = value
        self.write("running")

    @contextmanager
    def measure(self, stage):
        if self.cuda:
            torch.cuda.synchronize(self.device)
            # Drop cached loss-evaluation allocations between reconstruction chunks.
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
        start = perf_counter()
        try:
            yield
            if self.cuda:
                torch.cuda.synchronize(self.device)
        except BaseException:
            self.write("failed")
            raise
        else:
            self.stages[stage] = self.stages.get(stage, 0.0) + perf_counter() - start
            if self.cuda:
                for kind in self.peaks:
                    self.peaks[kind] = max(
                        self.peaks[kind],
                        getattr(torch.cuda, "max_memory_" + kind)(self.device),
                    )

    def write(self, status, **metadata):
        self.metadata.update(metadata)
        total = sum(self.stages.values())
        common = dict(timestamp=datetime.now().isoformat(), status=status,
                      device=str(self.device), **self.metadata)
        timing = dict(common, total_sec=total, total_min=total / 60,
                      **self.stages)
        memory = dict(common, elapsed_seconds=total, gpu_available=self.cuda)
        if self.cuda:
            memory["device_name"] = torch.cuda.get_device_name(self.device)
            for kind, peak in self.peaks.items():
                for prefix, value in (
                    ("baseline", self.baseline[kind]), ("peak", peak),
                    ("incremental_peak", max(0, peak - self.baseline[kind])),
                ):
                    memory[f"{prefix}_{kind}_bytes"] = value
                    memory[f"{prefix}_{kind}_mib"] = value / 2**20
        scope = ("Filtering/setup and backprojection including HU calibration; "
                 "excludes data loading, component export, image losses, and output saving. "
                 "Streaming filtering is included in backprojection time. "
                 "Memory is the maximum across measured reconstruction stages, "
                 "including resident model tensors; not device-wide GPU usage.")
        self.directory.mkdir(parents=True, exist_ok=True)
        for suffix, fields in (("timing", timing), ("memory", memory)):
            path = self.directory / f"katnet_{suffix}.log"
            path.write_text(
                f"KatNet inference {suffix}\nscope: {scope}\n" +
                "".join(f"{key}: {value}\n" for key, value in fields.items()),
                encoding="utf-8",
            )
            if status != "running":
                logger.info("Inference %s report: %s", suffix, path.resolve())
        if status == "success":
            logger.info("Reconstruction: %.3f s; peak allocated GPU memory: %s MiB",
                        total, memory.get("peak_allocated_mib", "N/A (CPU)"))
