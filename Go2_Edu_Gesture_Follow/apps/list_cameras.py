"""Find your cameras: shows each one for a moment so you can pick the right number.

    python apps/list_cameras.py

For each camera that opens, a window shows its picture. Press any key for the next one.
Then put the right number in configs/default.yaml -> camera: webcam_index.
"""

import sys

import cv2

backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
found = []
for index in range(6):
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        continue
    ok, img = False, None
    for _ in range(10):  # the first frames are often black while the camera starts
        ok, img = cap.read()
    cap.release()
    if not ok or img is None:
        print(f"camera {index}: opens but gives no picture")
        continue
    brightness = img.mean()
    found.append(index)
    print(
        f"camera {index}: {img.shape[1]}x{img.shape[0]}, brightness {brightness:.0f}"
        f"{'  (very dark: probably the infrared / face-login camera)' if brightness < 20 else ''}"
    )
    cv2.putText(
        img,
        f"camera {index} - press any key",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2,
    )
    cv2.imshow("which camera?", img)
    cv2.waitKey(0)
cv2.destroyAllWindows()
print(f"cameras found: {found}" if found else "no camera found")
