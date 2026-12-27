import numpy as np


def convolve2d(channel, kernel):
    # Apply a small kernel to a single 2D grid of pixel values.
    # True convolution flips the kernel first; for symmetric kernels
    # (blur, sharpen) this changes nothing, for Sobel it only flips the sign.
    kernel = np.asarray(kernel, dtype=np.float64)
    if kernel.ndim != 2 or kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError("kernel must be a 2D grid with odd height and width")

    flipped = kernel[::-1, ::-1]
    kh, kw = flipped.shape
    pad_y, pad_x = kh // 2, kw // 2

    # Border pixels have missing neighbours, so the edge pixels are repeated outward.
    padded = np.pad(channel.astype(np.float64), ((pad_y, pad_y), (pad_x, pad_x)), mode="edge")

    height, width = channel.shape
    result = np.zeros((height, width), dtype=np.float64)

    # Instead of looping over every pixel, loop over the kernel cells (only 9 for 3x3).
    # Each iteration adds one shifted copy of the whole image, scaled by that kernel value.
    for dy in range(kh):
        for dx in range(kw):
            result += flipped[dy, dx] * padded[dy:dy + height, dx:dx + width]
    return result


def convolve2d_slow(channel, kernel):
    # Reference version: one pixel at a time, plain Python loops.
    # Used by the tests (to prove the fast version is correct) and by the benchmark.
    kernel = np.asarray(kernel, dtype=np.float64)
    flipped = kernel[::-1, ::-1]
    kh, kw = flipped.shape
    pad_y, pad_x = kh // 2, kw // 2
    padded = np.pad(channel.astype(np.float64), ((pad_y, pad_y), (pad_x, pad_x)), mode="edge")

    height, width = channel.shape
    result = np.zeros((height, width), dtype=np.float64)

    for y in range(height):
        for x in range(width):
            total = 0.0
            for dy in range(kh):
                for dx in range(kw):
                    total += flipped[dy, dx] * padded[y + dy, x + dx]
            result[y, x] = total
    return result


def clip_to_pixels(values):
    # Pixel values must stay between 0 and 255.
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)
