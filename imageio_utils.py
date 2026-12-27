import numpy as np
from PIL import Image


def load_image(path):
    # Always convert to RGB so every input (PNG with alpha, palette, gray) behaves the same.
    try:
        with Image.open(path) as img:
            return np.array(img.convert("RGB"))
    except FileNotFoundError:
        raise FileNotFoundError("image not found: %s" % path)
    except OSError as exc:
        raise ValueError("could not read '%s' as an image: %s" % (path, exc))


def save_image(array, path):
    Image.fromarray(array).save(path)


def side_by_side(before, after, gap=12):
    # Put the original and the result next to each other for README screenshots.
    if before.ndim == 2:
        before = np.stack([before] * 3, axis=2)
    if after.ndim == 2:
        after = np.stack([after] * 3, axis=2)
    height = max(before.shape[0], after.shape[0])
    canvas = np.full((height, before.shape[1] + gap + after.shape[1], 3), 255, dtype=np.uint8)
    canvas[:before.shape[0], :before.shape[1]] = before
    canvas[:after.shape[0], before.shape[1] + gap:] = after
    return canvas
