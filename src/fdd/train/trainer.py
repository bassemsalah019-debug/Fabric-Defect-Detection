"""Ultralytics training wrapper with hardware-aware defaults.

Target hardware: one RTX 2000 Ada, 16 GB.  This GPU is **VRAM-rich and
compute-modest** -- roughly a sixth of a 4090's throughput with the same class
of memory.  Every default below follows from that asymmetry:

* ``amp=True`` -- Ada has native BF16/FP16 tensor cores; this is the single
  largest free speedup and costs no accuracy at these resolutions.
* ``batch`` small, ``imgsz`` large -- the opposite of the usual advice, because
  we are trading the resource we have (memory) for the one we lack (FLOPs) only
  where it buys accuracy, i.e. resolution.
* ``cache="disk"`` -- decoding 2446x1000 JPEGs is a real CPU cost per epoch.
* ``close_mosaic=10`` -- mosaic is actively harmful in the final epochs for
  extreme-aspect-ratio objects, which is most of this dataset.
* SGD lr0 0.01 / momentum 0.937 / wd 5e-4 -- the schedule both reference papers
  report (Jin et al. 2025 §4.2; Kang & Yang 2025 §4.1), so our numbers stay
  comparable to their Table 4.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class TrainConfig:
    """One experiment.  Serialise it next to every result -- that is the audit trail."""

    data: str                                  # path to data.yaml
    model: str = "yolo11m.pt"
    name: str = "run"
    project: str = "artifacts/runs"
    imgsz: int = 640
    epochs: int = 60
    batch: int = 8
    device: str = "0"
    workers: int = 8
    optimizer: str = "SGD"
    lr0: float = 0.01
    lrf: float = 0.01
    momentum: float = 0.937
    weight_decay: float = 5e-4
    warmup_epochs: float = 3.0
    amp: bool = True
    cache: str | bool = False                  # "disk" once disk allows it
    close_mosaic: int = 10
    patience: int = 20
    seed: int = 42
    cos_lr: bool = True
    # augmentation -- fabric has no meaningful vertical semantics, but flipud
    # would mirror warp/weft direction, so it stays off.
    fliplr: float = 0.5
    flipud: float = 0.0
    mosaic: float = 1.0
    scale: float = 0.5
    degrees: float = 0.0                       # rotation destroys warp/weft axes
    shear: float = 0.0
    copy_paste: float = 0.0                    # raised in M5 step 3
    extra: dict = field(default_factory=dict)

    def to_kwargs(self) -> dict:
        d = asdict(self)
        extra = d.pop("extra", {}) or {}
        d.update(extra)
        return d


def train(cfg: TrainConfig, *, resume: bool = False):
    """Run one Ultralytics training job.  Returns ``(results, elapsed_seconds)``."""
    from ultralytics import YOLO

    model = YOLO(cfg.model)
    kwargs = cfg.to_kwargs()
    kwargs.pop("model")
    t0 = time.time()
    results = model.train(resume=resume, **kwargs)
    return results, time.time() - t0


def best_weights(cfg: TrainConfig) -> Path:
    return Path(cfg.project) / cfg.name / "weights" / "best.pt"


def describe(cfg: TrainConfig, elapsed: float | None = None) -> str:
    """Markdown block for ``docs/RESULTS.md`` -- the reproducibility record."""
    d = asdict(cfg)
    d.pop("extra", None)
    lines = ["| setting | value |", "|---|---|"]
    lines += [f"| {k} | `{v}` |" for k, v in d.items()]
    if elapsed is not None:
        lines.append(f"| wall-clock | {elapsed / 60:.1f} min "
                     f"({elapsed / max(cfg.epochs, 1):.1f} s/epoch) |")
    return "\n".join(lines) + "\n"
