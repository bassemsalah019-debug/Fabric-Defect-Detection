"""One place that knows where everything lives, so the notebook has no paths in it.

``Project.load()`` reassembles the whole M1 state -- records, folds, COCO GT,
on-disk image index -- in a few seconds from the artefacts ``scripts/00_setup_data.py``
already wrote, and re-runs the gate every time.  Cheap paranoia: the gate takes
about a second and catches a corrupted interim file before a 3-hour training run
does.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .data import convert, images, split


@dataclass
class Project:
    root: Path
    zips: Path
    raw: Path = field(init=False)
    interim: Path = field(init=False)
    processed: Path = field(init=False)
    artifacts: Path = field(init=False)
    reports: Path = field(init=False)
    runs: Path = field(init=False)
    predictions: Path = field(init=False)
    docs: Path = field(init=False)

    def __post_init__(self) -> None:
        self.root = Path(self.root).resolve()
        self.zips = Path(self.zips).resolve()
        self.raw = self.root / "data" / "raw"
        self.interim = self.root / "data" / "interim"
        self.processed = self.root / "data" / "processed"
        self.artifacts = self.root / "artifacts"
        self.reports = self.artifacts / "reports"
        self.runs = self.artifacts / "runs"
        self.predictions = self.artifacts / "predictions"
        self.docs = self.root / "docs"

    # -- paths -------------------------------------------------------------
    @property
    def train1_json(self) -> Path:
        return self.raw / "train1" / "Annotations" / "anno_train.json"

    @property
    def train2_json(self) -> Path:
        return self.raw / "train2" / "Annotations" / "anno_train.json"

    @property
    def coco_json(self) -> Path:
        return self.interim / "annotations_coco.json"

    @property
    def folds_json(self) -> Path:
        return self.interim / "folds.json"

    @property
    def results_md(self) -> Path:
        return self.docs / "RESULTS.md"

    def mkdirs(self) -> None:
        for d in (self.interim, self.processed, self.reports, self.runs,
                  self.predictions, self.docs):
            d.mkdir(parents=True, exist_ok=True)

    # -- state -------------------------------------------------------------
    def image_index(self) -> dict[str, dict[str, Path]]:
        """``{"defect": {...}, "normal": {...}, "testA": {...}, "testB": {...}}``."""
        return images.build_index(self.raw)

    def flat_index(self, idx: dict[str, dict[str, Path]] | None = None) -> dict[str, Path]:
        """Defect + normal merged -- what the dataset builders consume."""
        idx = idx or self.image_index()
        return {**idx["defect"], **idx["normal"]}

    def load(self, *, with_normal: bool = True) -> "ProjectState":
        idx = self.image_index() if self.raw.exists() else {"defect": {}, "normal": {},
                                                            "testA": {}, "testB": {}}
        normal1 = sorted(n for n, p in idx["normal"].items() if "train1" in p.parts)
        normal2 = sorted(n for n, p in idx["normal"].items() if "train2" in p.parts)
        if not with_normal:
            normal1 = normal2 = []

        records = convert.build_dataset(self.train1_json, self.train2_json, normal1, normal2)
        stats = convert.verify(records, strict_normal=bool(normal1 or normal2))

        if self.folds_json.exists():
            payload = json.loads(self.folds_json.read_text(encoding="utf-8"))
            fold_of = {k: int(v) for k, v in payload["assignment"].items()}
            fold_report = payload.get("report", {})
        else:
            labels = [r.labels for r in records]
            folds = split.iterative_stratification(labels, 5, 42)
            fold_of = {r.file_name: int(f) for r, f in zip(records, folds)}
            fold_report = split.fold_report(labels, folds, 5)

        # Records built before extraction have no normal images, so a stale
        # folds.json may not cover everything now on disk.
        missing = [r.file_name for r in records if r.file_name not in fold_of]
        if missing:
            labels = [r.labels for r in records]
            folds = split.iterative_stratification(labels, 5, 42)
            fold_of = {r.file_name: int(f) for r, f in zip(records, folds)}
            fold_report = split.fold_report(labels, folds, 5)

        return ProjectState(self, records, stats, fold_of, fold_report, idx)


@dataclass
class ProjectState:
    project: Project
    records: list
    stats: dict
    fold_of: dict[str, int]
    fold_report: dict
    index: dict[str, dict[str, Path]]

    @property
    def defect(self) -> list:
        return [r for r in self.records if r.is_defect]

    @property
    def normal(self) -> list:
        return [r for r in self.records if not r.is_defect]

    @property
    def boxes(self) -> list:
        return [b for r in self.records for b in r.boxes]

    @property
    def flat_index(self) -> dict[str, Path]:
        return {**self.index["defect"], **self.index["normal"]}

    def val_files(self, fold: int = 0, *, defect_only: bool = True) -> list[str]:
        """File names in the held-out fold.  Full-image evaluation runs on these."""
        pool = self.defect if defect_only else self.records
        return [r.file_name for r in pool if self.fold_of.get(r.file_name, -1) == fold]

    def coco(self) -> dict:
        p = self.project.coco_json
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return convert.to_coco(self.records, include_normal=True)


def find_project(start: str | Path | None = None) -> Project:
    """Walk up from ``start`` to the folder holding ``pyproject.toml``."""
    here = Path(start or Path.cwd()).resolve()
    for cand in (here, *here.parents):
        if (cand / "pyproject.toml").exists() and (cand / "src" / "fdd").exists():
            return Project(cand, cand.parent)
    raise FileNotFoundError(f"no fabric-defect-detection root above {here}")
