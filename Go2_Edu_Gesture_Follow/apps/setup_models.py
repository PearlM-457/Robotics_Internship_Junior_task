"""One-time model setup for vision and gestures (~20 MB).

* data/models/yolo11n-pose.onnx: comes with the repository (Ultralytics YOLO11n-pose exported
  to ONNX, AGPL-3.0); checked by sha256 here.
* data/models/hand_shapes.npz: our own small "Forward"-hand classifier, comes with the repo.
* data/models/gesture_recognizer.task: MediaPipe Gesture Recognizer, downloaded from Google.

    python apps/setup_models.py
"""

import hashlib
import urllib.request
from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "data" / "models"
YOLO_SHA256 = "978822b83eeba27b2087031d3f1b9ff8cb98ef0ca4a474fe51d7e2bf1ae28b71"
GESTURE_URL = (
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
    "gesture_recognizer/float16/1/gesture_recognizer.task"
)


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    yolo = MODELS / "yolo11n-pose.onnx"
    if not yolo.is_file():
        print(
            f"MISSING {yolo}: it comes with the repository (git pull again), or export it "
            "yourself: pip install ultralytics; yolo export model=yolo11n-pose.pt format=onnx"
        )
    else:
        ok = hashlib.sha256(yolo.read_bytes()).hexdigest() == YOLO_SHA256
        print(f"{'ok' if ok else 'CHANGED (sha256 differs)'}  {yolo.name}")
    task = MODELS / "gesture_recognizer.task"
    if not task.is_file():
        print(f"downloading {task.name} ...")
        with urllib.request.urlopen(GESTURE_URL, timeout=60) as r:
            task.write_bytes(r.read())
    print(f"ok  {task.name} ({task.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
