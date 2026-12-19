"""Re-ID by clothes colour: same person matches, different clothes don't."""

import numpy as np

from companion.perception.detector import Detection
from companion.perception.reid import Gallery, appearance, similarity


def person_image(shirt_bgr, trousers_bgr, noise=0, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((480, 640, 3), 200, np.uint8)
    img[100:250, 270:370] = shirt_bgr
    img[250:420, 270:370] = trousers_bgr
    if noise:
        img = np.clip(img.astype(int) + rng.integers(-noise, noise, img.shape), 0, 255).astype(
            np.uint8
        )
    return img


BOX = Detection((260, 40, 380, 440), 0.9, np.zeros((17, 3)))


def test_same_clothes_similar_different_clothes_not():
    red_blue = appearance(person_image((30, 30, 200), (150, 60, 20)), BOX)
    red_blue_noisy = appearance(person_image((35, 25, 190), (140, 70, 25), noise=15, seed=1), BOX)
    green_yellow = appearance(person_image((40, 160, 40), (20, 200, 220)), BOX)
    assert similarity(red_blue, red_blue_noisy) > 0.55  # noisy pixels, slightly other shades
    assert similarity(red_blue, green_yellow) < 0.2


def test_gallery_relocks_the_right_person():
    g = Gallery(threshold=0.5)
    target = person_image((30, 30, 200), (150, 60, 20))
    for _ in range(5):
        g.update(target, BOX)
    scene = np.full((480, 640, 3), 200, np.uint8)
    scene[100:250, 70:170] = (40, 160, 40)  # someone else on the left
    scene[250:420, 70:170] = (20, 200, 220)
    scene[100:250, 470:570] = (30, 30, 200)  # our person, now on the right
    scene[250:420, 470:570] = (150, 60, 20)
    other = Detection((60, 40, 180, 440), 0.9, np.zeros((17, 3)))
    ours = Detection((460, 40, 580, 440), 0.9, np.zeros((17, 3)))
    tid, score = g.best_match(scene, [(5, other), (9, ours)])
    assert tid == 9 and score > 0.5


def test_no_match_below_threshold():
    g = Gallery(threshold=0.5)
    g.update(person_image((30, 30, 200), (150, 60, 20)), BOX)
    tid, _ = g.best_match(person_image((40, 160, 40), (20, 200, 220)), [(3, BOX)])
    assert tid is None
