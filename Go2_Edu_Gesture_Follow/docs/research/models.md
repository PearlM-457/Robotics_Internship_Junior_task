# Models used

| Model | File | Source | Licence | Size |
|---|---|---|---|---|
| YOLO11n-pose (people + 17 keypoints) | `data/models/yolo11n-pose.onnx` | Ultralytics YOLO11n-pose (v8.4.0 assets), exported to ONNX (opset 17, 640 × 640) with `ultralytics` 8.4 | AGPL-3.0 (Ultralytics) | 12 MB |
| Gesture Recognizer | `data/models/gesture_recognizer.task` | Google MediaPipe, `apps/setup_models.py` downloads it | Apache-2.0 | ~8 MB |
| himloco Go2 walker (3D sim only) | `data/go2_sim/himloco.npz` | rl_sar @ 376d42c `policy/go2/himloco/himloco.pt` (md5 80875bb…), weights read without PyTorch | Apache-2.0 (rl_sar) | 1 MB |

**No PyTorch anywhere** on the Windows side: YOLO runs on onnxruntime, MediaPipe on its own runtime, and the walker in numpy. That saves ~1 GB of disk.

Check that our ONNX decoder matches Ultralytics: on Ultralytics' two sample images, boxes and scores were identical, and keypoints identical except points outside the image, which Ultralytics clips to the image border (they're invisible anyway).

To re-export the YOLO model (any machine with internet): `pip install ultralytics`, then
`python -c "from ultralytics import YOLO; YOLO('yolo11n-pose.pt').export(format='onnx', imgsz=640, opset=17, simplify=True)"`.
