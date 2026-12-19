"""Person detector: YOLO11n-pose as an ONNX model, run with onnxruntime (no PyTorch).

One model gives, for every person: a box, a confidence, and 17 body keypoints
(COCO order: 0 nose, 5/6 left/right shoulder, 11/12 left/right hip, ...).
The keypoints are used to estimate which way the person faces.

Model file: data/models/yolo11n-pose.onnx (exported from Ultralytics YOLO11n-pose,
AGPL-3.0). See docs/research/models.md.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

NOSE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 0, 5, 6, 11, 12


@dataclass(frozen=True)
class Detection:
    """One person in one image. Pixels: x right, y down.

    Attributes:
        box: (x1, y1, x2, y2) [px].
        score: confidence 0..1.
        keypoints: 17 x 3 array (x [px], y [px], visibility 0..1).
    """

    box: tuple[float, float, float, float]
    score: float
    keypoints: np.ndarray

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]


def letterbox(img: np.ndarray, size: int = 640) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping aspect ratio and pad to size x size (grey). Returns image, scale, pad."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top : top + nh, left : left + nw] = cv2.resize(
        img, (nw, nh), interpolation=cv2.INTER_LINEAR
    )
    return out, r, (left, top)


def decode(
    output: np.ndarray, r: float, pad: tuple[int, int], conf: float, iou: float, max_det: int = 50
) -> list[Detection]:
    """Turn the raw (1, 56, N) model output into Detections in original image pixels."""
    pred = output[0].T  # N x 56: cx, cy, w, h, score, 17 * (x, y, v)
    pred = pred[pred[:, 4] >= conf]
    if len(pred) == 0:
        return []
    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], axis=1)  # x, y, w, h for NMS
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), pred[:, 4].tolist(), conf, iou)
    keep = np.array(keep).reshape(-1)[:max_det]
    left, top = pad
    dets = []
    for i in keep:
        x, y, w, h = boxes[i]
        box = ((x - left) / r, (y - top) / r, (x + w - left) / r, (y + h - top) / r)
        k = pred[i, 5:].reshape(17, 3).copy()
        k[:, 0] = (k[:, 0] - left) / r
        k[:, 1] = (k[:, 1] - top) / r
        dets.append(Detection(tuple(float(v) for v in box), float(pred[i, 4]), k))
    return sorted(dets, key=lambda d: -d.score)


class PoseDetector:
    """Detect people (with keypoints) in BGR images."""

    def __init__(
        self, model_path: Path, conf: float = 0.45, iou: float = 0.5, threads: int = 0
    ) -> None:
        import onnxruntime as ort

        if not Path(model_path).is_file():
            raise FileNotFoundError(f"{model_path} missing: run `python apps/setup_models.py`")
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(model_path), opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.size = int(self.session.get_inputs()[0].shape[2])
        self.conf, self.iou = conf, iou

    def __call__(self, image_bgr: np.ndarray) -> list[Detection]:
        img, r, pad = letterbox(image_bgr, self.size)
        x = img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0  # RGB, NCHW
        out = self.session.run(None, {self.input_name: np.ascontiguousarray(x)})[0]
        return decode(out, r, pad, self.conf, self.iou)
