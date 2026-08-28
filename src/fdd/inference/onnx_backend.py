"""Minimal ONNX Runtime backend, API-compatible with Ultralytics' YOLO.predict.

Why this exists
---------------
The Streamlit Cloud deployment kept failing for reasons that all traced back to
one dependency: ``ultralytics`` declares ``opencv-python`` (the GUI build), which
links ``libGL.so.1`` at import, and it pulls in torch (~800 MB) even when the
model is an ONNX graph. On a 2.7 GB container running Debian trixie and Python
3.14, that combination is three separate points of failure -- a renamed system
package, a memory ceiling, and wheel availability.

Driving the graph directly removes all three. The dependency tree becomes
numpy + onnxruntime + opencv-python-headless, with no system libraries.

This class exposes exactly the surface ``TiledPredictor`` uses -- ``predict()``
returning objects with ``.boxes.xyxy/.conf/.cls`` -- so the tiling, seam-filter
and fusion code is shared verbatim between GPU training runs and the cloud demo.
Nothing about the detection logic is duplicated or re-derived.

Verified against the Ultralytics path on real images before deployment; see
``tests/test_onnx_backend.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------
# tensor shims -- TiledPredictor calls .cpu().numpy(), so mimic that
# --------------------------------------------------------------------------
class _Arr:
    def __init__(self, a: np.ndarray):
        self._a = a

    def cpu(self):
        return self

    def numpy(self):
        return self._a

    def __len__(self):
        return len(self._a)


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = _Arr(xyxy)
        self.conf = _Arr(conf)
        self.cls = _Arr(cls)

    def __len__(self):
        return len(self.xyxy)


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


# --------------------------------------------------------------------------
def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Resize preserving aspect ratio and pad to ``size`` x ``size``.

    Returns ``(padded, scale, pad_x, pad_y)`` so predictions can be mapped back.
    Padding is grey (114) to match the value Ultralytics trains with -- using a
    different fill shifts the input distribution at the borders.
    """
    import cv2

    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

    out = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    out[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return out, r, pad_x, pad_y


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Standard greedy NMS on xyxy boxes. Returns kept indices, score-ordered."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = scores.argsort()[::-1]

    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


class OnnxYOLO:
    """Drop-in replacement for ``ultralytics.YOLO`` restricted to ONNX detect."""

    def __init__(self, model_path: str | Path, task: str = "detect",
                 *, low_memory: bool = False, max_batch: int = 0):
        """``low_memory`` trades a little speed for a much lower peak RSS.

        Measured on the 4-view path at imgsz=1024 (see the commit that added
        this): peak resident memory reaches **1,952 MB** with default settings
        and does not come back down, because onnxruntime's CPU **arena
        allocator** grows and retains. Batch size barely moves it -- the arena
        is the cost, not the batch.

        On a ~2.7 GB Streamlit Cloud container that is enough to get the process
        killed, which surfaces as the generic "Oh no" page with no traceback,
        since an OOM kill is not a Python exception.

        ``low_memory=True`` disables the arena and caps threads;
        ``max_batch`` additionally chunks the views so transient activations
        never all coexist.
        """
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if low_memory:
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            opts.intra_op_num_threads = 2
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(model_path), sess_options=opts,
                                            providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.max_batch = max_batch

    def predict(self, crops, *, imgsz: int = 1024, conf: float = 0.001,
                iou: float = 0.65, max_det: int = 300, **_ignored):
        """Run the graph on a list of BGR arrays; return Ultralytics-like results.

        Extra keyword arguments (``device``, ``half``, ``verbose``, ``batch``)
        are accepted and ignored so the call site does not have to branch on
        which backend is in use.
        """
        if isinstance(crops, np.ndarray) and crops.ndim == 3:
            crops = [crops]

        batch, meta = [], []
        for c in crops:
            padded, r, px, py = letterbox(c, imgsz)
            rgb = padded[:, :, ::-1].astype(np.float32) / 255.0
            batch.append(rgb.transpose(2, 0, 1))
            meta.append((r, px, py))

        # Chunk the forward pass when max_batch is set, so transient
        # activations for all views never coexist. Results are concatenated, so
        # everything downstream is unchanged.
        step = self.max_batch or len(batch)
        chunks = [self.session.run([self.output_name],
                                   {self.input_name: np.stack(batch[i:i + step])})[0]
                  for i in range(0, len(batch), step)]
        raw = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]

        results = []
        for bi in range(raw.shape[0]):
            # YOLO11 detect head: (4 + nc, anchors), boxes as cx,cy,w,h in the
            # letterboxed input frame.
            pred = raw[bi].T                       # (anchors, 4 + nc)
            xywh, cls_scores = pred[:, :4], pred[:, 4:]

            best = cls_scores.argmax(axis=1)
            score = cls_scores[np.arange(len(best)), best]
            keep = score >= conf
            xywh, score, best = xywh[keep], score[keep], best[keep]

            if len(xywh) == 0:
                results.append(_Result(_Boxes(np.zeros((0, 4), np.float32),
                                              np.zeros(0, np.float32),
                                              np.zeros(0, np.int64))))
                continue

            cx, cy, w, h = xywh.T
            boxes = np.stack([cx - w / 2, cy - h / 2,
                              cx + w / 2, cy + h / 2], axis=1)

            # Undo the letterbox: remove padding, then the resize scale.
            r, px, py = meta[bi]
            boxes[:, [0, 2]] -= px
            boxes[:, [1, 3]] -= py
            boxes /= r

            src_h, src_w = crops[bi].shape[:2]
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, src_w)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, src_h)

            # Class-aware NMS, matching Ultralytics' default behaviour: offset
            # each class into its own coordinate band so boxes of different
            # classes never suppress one another.
            offset = best.astype(np.float32) * (max(src_w, src_h) + 1.0)
            kept = nms(boxes + offset[:, None], score, iou)[:max_det]

            results.append(_Result(_Boxes(
                boxes[kept].astype(np.float32),
                score[kept].astype(np.float32),
                best[kept].astype(np.int64))))
        return results
