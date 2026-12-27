import numpy as np

from convolution import convolve2d, clip_to_pixels

BOX_BLUR = np.ones((3, 3)) / 9.0

GAUSSIAN_BLUR = np.array([
    [1, 2, 1],
    [2, 4, 2],
    [1, 2, 1],
]) / 16.0

SHARPEN = np.array([
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0],
])

EMBOSS = np.array([
    [-2, -1, 0],
    [-1, 0, 1],
    [0, 1, 2],
])

SOBEL_X = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1],
])

SOBEL_Y = np.array([
    [-1, -2, -1],
    [0, 0, 0],
    [1, 2, 1],
])


def apply_kernel(image, kernel):
    # Gray images are 2D; colour images are 3D (height, width, 3 channels).
    # Each colour channel is filtered on its own.
    if image.ndim == 2:
        return clip_to_pixels(convolve2d(image, kernel))
    channels = [convolve2d(image[:, :, c], kernel) for c in range(image.shape[2])]
    return clip_to_pixels(np.stack(channels, axis=2))


def to_grayscale(image):
    # Weighted mix: human eyes see green as brightest and blue as darkest.
    if image.ndim == 2:
        return image.copy()
    weights = np.array([0.299, 0.587, 0.114])
    return clip_to_pixels(image[:, :, :3].astype(np.float64) @ weights)


def box_blur(image):
    return apply_kernel(image, BOX_BLUR)


def gaussian_blur(image):
    return apply_kernel(image, GAUSSIAN_BLUR)


def sharpen(image):
    return apply_kernel(image, SHARPEN)


def emboss(image):
    # Emboss looks flat gray on flat areas, so shift the result to mid-gray.
    gray = to_grayscale(image).astype(np.float64)
    return clip_to_pixels(convolve2d(gray, EMBOSS) + 128)


def edges(image):
    # Sobel: one kernel finds left-right brightness changes, the other finds
    # top-bottom changes. The edge strength is the length of the two combined.
    gray = to_grayscale(image).astype(np.float64)
    gx = convolve2d(gray, SOBEL_X)
    gy = convolve2d(gray, SOBEL_Y)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    return clip_to_pixels(magnitude)


def invert(image):
    return 255 - image


def brightness(image, amount=40):
    return clip_to_pixels(image.astype(np.float64) + amount)


def contrast(image, factor=1.5):
    # Push values away from mid-gray (128) to widen the difference between dark and light.
    return clip_to_pixels((image.astype(np.float64) - 128) * factor + 128)


FILTERS = {
    "blur": box_blur,
    "gaussian": gaussian_blur,
    "sharpen": sharpen,
    "emboss": emboss,
    "edges": edges,
    "gray": to_grayscale,
    "invert": invert,
    "brightness": brightness,
    "contrast": contrast,
}


def apply_chain(image, names):
    # Run filters one after another: "gaussian,edges" blurs first, then finds edges.
    for name in names:
        if name not in FILTERS:
            raise ValueError("unknown filter '%s' (choose from: %s)" % (name, ", ".join(sorted(FILTERS))))
        image = FILTERS[name](image)
    return image
