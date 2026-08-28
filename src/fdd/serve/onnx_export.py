"""Export the trained detector to ONNX for deployment.

Why ONNX rather than shipping the .pt
-------------------------------------
The training checkpoint drags in the whole PyTorch + Ultralytics training stack
(~2.5 GB of dependencies) and pins a CUDA build.  An ONNX graph runs under
``onnxruntime`` on CPU or GPU, in a container a fraction of the size, with no
Python-version coupling to the training environment.

Batch dimension is dynamic on purpose: the tiled predictor submits **4 views per
image** in one call (3 strips + global), and with hflip TTA that becomes 8.  A
graph frozen at batch=1 would force four sequential sessions and roughly quadruple
latency.

``imgsz`` must match what the model was trained at (1024 for the tiled runs) --
exporting at a different size silently changes the effective object scale and
quietly degrades accuracy with no error.
"""

from __future__ import annotations

import time
from pathlib import Path


def export(
    weights: str | Path,
    *,
    imgsz: int = 1024,
    half: bool = True,
    dynamic: bool = True,
    simplify: bool = True,
    opset: int = 12,
) -> Path:
    """Export ``weights`` to ONNX beside itself.  Returns the .onnx path."""
    from ultralytics import YOLO

    weights = Path(weights)
    if not weights.exists():
        raise FileNotFoundError(weights)

    model = YOLO(str(weights))
    t0 = time.time()
    out = model.export(format="onnx", imgsz=imgsz, half=half, dynamic=dynamic,
                       simplify=simplify, opset=opset)
    path = Path(out)
    print(f"exported in {time.time() - t0:.1f}s -> {path} "
          f"({path.stat().st_size / 1024**2:.1f} MB)")
    return path


def verify(onnx_path: str | Path, *, imgsz: int = 1024) -> dict:
    """Load the graph and confirm its I/O shapes are what serving expects."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path),
                                providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    outs = [(o.name, o.shape) for o in sess.get_outputs()]
    info = {
        "input_name": inp.name,
        "input_shape": inp.shape,
        "outputs": outs,
        "providers": ort.get_available_providers(),
        "dynamic_batch": not isinstance(inp.shape[0], int),
    }
    print(f"  input   : {inp.name} {inp.shape}")
    for n, s in outs:
        print(f"  output  : {n} {s}")
    print(f"  dynamic batch: {info['dynamic_batch']}")
    print(f"  providers: {info['providers']}")
    return info


if __name__ == "__main__":
    import argparse

    ROOT = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path,
                    default=ROOT / "artifacts/runs/e01_tiled1000/weights/best.pt")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--no-half", action="store_true")
    args = ap.parse_args()

    print("=" * 66)
    print("ONNX EXPORT")
    print("=" * 66)
    path = export(args.weights, imgsz=args.imgsz, half=not args.no_half)
    print("\n--- verification ---")
    verify(path, imgsz=args.imgsz)
    print("\nNEXT: uvicorn fdd.serve.api:app --host 0.0.0.0 --port 8000")
