#!/usr/bin/env python3
"""Chain M2-eval -> M3-build -> M3-train -> M3-eval -> submission, unattended.

    python scripts/run_pipeline.py --wait-for-m2

Exists so the GPU is not idle between check-ins: the whole remaining pipeline is
~10 h and every stage's input is the previous stage's output, so there is no
decision to make in between -- except one.

The exception is the M2 leak gate.  If the 640 control scores **above 0.50**,
the split is leaking (the published ceiling on this data is 0.442), and every
downstream comparison would be measured against a number that means nothing.
That is the one case where this script stops rather than burning nine more
hours producing a confidently wrong ablation table.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
REPORTS = ROOT / "artifacts" / "reports"

# Above this, the control is doing better than any published result on the full
# 20-class set -- which means it is seeing its validation data, not learning.
M2_LEAK_CEILING = 0.50


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(stage: str, args: list[str]) -> int:
    log(f"START {stage}: {' '.join(args)}")
    t0 = time.time()
    rc = subprocess.run([PY, *args], cwd=ROOT).returncode
    log(f"{'OK  ' if rc == 0 else 'FAIL'} {stage} rc={rc} "
        f"({(time.time() - t0) / 60:.1f} min)")
    return rc


def wait_for_m2(weights: Path, poll: int = 60, timeout_h: float = 8.0,
                epochs: int = 60, stall_minutes: float = 12.0) -> bool:
    """Block until the M2 run finishes -- by completion OR by early stop.

    ``best.pt`` appears after the first epoch, so its existence proves nothing.
    Two real end conditions:

    * ``results.csv`` reaches the configured epoch count, or
    * it stops growing for ``stall_minutes``.  Ultralytics' ``patience=20`` can
      end training well short of 60 epochs, and a waiter that only knows how to
      count to 60 would then sit idle until its timeout with a finished model on
      disk.  A stall also catches a crashed trainer, which is worth detecting in
      minutes rather than hours.
    """
    csv = weights.parents[1] / "results.csv"
    deadline = time.time() + timeout_h * 3600
    last_n, last_change = -1, time.time()
    log(f"waiting for M2 to finish ({csv})")

    while time.time() < deadline:
        n_epochs = 0
        if csv.exists():
            lines = [l for l in csv.read_text(encoding="utf-8").splitlines() if l.strip()]
            n_epochs = max(len(lines) - 1, 0)

        if n_epochs != last_n:
            last_n, last_change = n_epochs, time.time()
            log(f"  ... {n_epochs}/{epochs} epochs")

        if n_epochs >= epochs and weights.exists():
            log(f"M2 finished: {n_epochs} epochs")
            time.sleep(20)          # let the final checkpoint flush
            return True

        stalled = (time.time() - last_change) / 60
        if stalled >= stall_minutes and n_epochs > 0 and weights.exists():
            log(f"M2 stopped early at {n_epochs}/{epochs} epochs "
                f"(no progress for {stalled:.0f} min -- patience={20} or a crash)")
            return True

        time.sleep(poll)

    log("TIMEOUT waiting for M2")
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-for-m2", action="store_true")
    ap.add_argument("--m3-epochs", type=int, default=None,
                    help="cut M3 short for a faster gate reading")
    ap.add_argument("--skip-m2-eval", action="store_true",
                    help="reuse artifacts/reports/eval_m2.json instead of "
                         "re-running it (avoids a duplicate RESULTS.md entry)")
    ap.add_argument("--skip-m3-build", action="store_true",
                    help="the tiled dataset is already materialised")
    ap.add_argument("--skip-submission", action="store_true")
    args = ap.parse_args()

    m2_weights = ROOT / "artifacts/runs/e00_baseline640/weights/best.pt"

    if args.wait_for_m2 and not wait_for_m2(m2_weights):
        return 1
    if not m2_weights.exists():
        log(f"FATAL: no M2 weights at {m2_weights}")
        return 2

    # ---- 1. evaluate the control -----------------------------------------
    m2_json = REPORTS / "eval_m2.json"
    if args.skip_m2_eval and m2_json.exists():
        log(f"reusing existing {m2_json.name}")
    elif run("eval-m2", ["scripts/20_evaluate.py", "--exp", "m2"]) != 0:
        log("M2 evaluation failed -- stopping")
        return 1

    m2_map = json.loads(m2_json.read_text(encoding="utf-8"))["result"]["mAP_50"]
    log(f"M2 mAP@0.5 = {m2_map:.4f}  (Jin et al. YOLOv8 = 0.427, best published = 0.442)")

    if m2_map > M2_LEAK_CEILING:
        log("=" * 68)
        log(f"HALT: M2 scored {m2_map:.4f} > {M2_LEAK_CEILING}.")
        log("The control is beating every published result on this dataset,")
        log("which means the val fold is leaking into training. Fix the split")
        log("before running M3 -- its +0.08 gate would be meaningless.")
        log("=" * 68)
        return 3

    # ---- 2. build + train the tiled model --------------------------------
    m3 = ["scripts/10_train.py", "--exp", "m3"]
    if args.m3_epochs:
        m3 += ["--epochs", str(args.m3_epochs)]
    if args.skip_m3_build:
        m3 += ["--skip-build"]
    if run("build+train-m3", m3) != 0:
        log("M3 training failed -- stopping")
        return 1

    # ---- 3. evaluate + ablate --------------------------------------------
    if run("eval-m3", ["scripts/20_evaluate.py", "--exp", "m3", "--ablation"]) != 0:
        log("M3 evaluation failed -- stopping")
        return 1

    m3_map = json.loads((REPORTS / "eval_m3.json").read_text(
        encoding="utf-8"))["result"]["mAP_50"]
    delta = m3_map - m2_map
    log("=" * 68)
    log(f"M2 {m2_map:.4f}  ->  M3 {m3_map:.4f}   delta {delta:+.4f}")
    log(f"M3 GATE (>= +0.08): {'PASSED' if delta >= 0.08 else 'FAILED'}")
    log("=" * 68)

    # ---- 4. submission ----------------------------------------------------
    # Emitted regardless of the gate: a shippable artefact from the better of
    # the two models is worth having even if the tiling gain disappointed.
    if not args.skip_submission:
        exp = "m3" if m3_map >= m2_map else "m2"
        run("submission", ["scripts/40_make_submission.py", "--exp", exp,
                           "--split", "testB"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
