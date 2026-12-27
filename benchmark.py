import time

import numpy as np

from convolution import convolve2d, convolve2d_slow
from filters import GAUSSIAN_BLUR


def time_it(func, image, repeats):
    best = None
    for _ in range(repeats):
        start = time.perf_counter()
        func(image, GAUSSIAN_BLUR)
        elapsed = time.perf_counter() - start
        best = elapsed if best is None else min(best, elapsed)
    return best


def main():
    rng = np.random.default_rng(0)
    print("%-12s %12s %12s %9s" % ("size", "loops (s)", "numpy (s)", "speedup"))
    for size in (64, 128, 256):
        image = rng.integers(0, 256, (size, size))
        slow = time_it(convolve2d_slow, image, 1)
        fast = time_it(convolve2d, image, 3)
        print("%-12s %12.4f %12.5f %8.0fx" % ("%dx%d" % (size, size), slow, fast, slow / fast))


if __name__ == "__main__":
    main()
