"""Frame sources: picking a camera by number."""


def test_webcam_number_in_the_source():
    import pytest

    from companion.io.sources import webcam_index_of

    assert webcam_index_of("webcam", 1) == 1
    assert webcam_index_of("webcam:2", 1) == 2
    assert webcam_index_of("video:x.mp4", 1) is None
    with pytest.raises(ValueError):
        webcam_index_of("webcam:abc", 1)


def test_replayed_video_keeps_the_recorded_times(tmp_path):
    import json

    import cv2
    import numpy as np

    from companion.io.sources import VideoSource

    path = tmp_path / "frames.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (32, 24))
    for _ in range(3):
        w.write(np.zeros((24, 32, 3), np.uint8))
    w.release()
    times = [1000.00, 1000.05, 1000.20]  # uneven, like a real camera
    (tmp_path / "frames.jsonl").write_text(
        "".join(json.dumps({"i": i, "t": t}) + "\n" for i, t in enumerate(times))
    )
    src = VideoSource(path)
    got = [src.read().t for _ in range(3)]
    assert got == times


def test_infrared_and_black_pictures_are_refused():
    import numpy as np

    from companion.io.sources import looks_like_colour_camera

    rng = np.random.default_rng(0)
    colour = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    grey = np.repeat(rng.integers(30, 200, (120, 160, 1), dtype=np.uint8), 3, axis=2)
    black = np.zeros((120, 160, 3), np.uint8)
    assert looks_like_colour_camera(colour)
    assert not looks_like_colour_camera(grey)  # infrared: R = G = B
    assert not looks_like_colour_camera(black)
