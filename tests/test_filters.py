import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main as cli
from convolution import convolve2d, convolve2d_slow
from filters import (BOX_BLUR, SHARPEN, apply_chain, box_blur, brightness, contrast,
                     edges, invert, to_grayscale)
from imageio_utils import load_image, save_image, side_by_side


class ConvolutionTests(unittest.TestCase):
    def test_known_answer(self):
        grid = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        # Centre pixel with a box blur is the average of all nine numbers: 45 / 9 = 5.
        self.assertAlmostEqual(convolve2d(grid, BOX_BLUR)[1, 1], 5.0)

    def test_identity_kernel_changes_nothing(self):
        identity = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]])
        grid = np.arange(25).reshape(5, 5)
        np.testing.assert_allclose(convolve2d(grid, identity), grid)

    def test_fast_matches_slow_reference(self):
        rng = np.random.default_rng(1)
        grid = rng.integers(0, 256, (12, 15))
        asym = np.array([[1, 2, 0], [0, -1, 3], [4, 0, 1]])
        np.testing.assert_allclose(convolve2d(grid, asym), convolve2d_slow(grid, asym))

    def test_even_kernel_is_rejected(self):
        with self.assertRaises(ValueError):
            convolve2d(np.zeros((4, 4)), np.ones((2, 2)))

    def test_output_keeps_input_shape(self):
        self.assertEqual(convolve2d(np.zeros((7, 9)), BOX_BLUR).shape, (7, 9))

    def test_border_pixels_use_repeated_edge(self):
        # An all-equal grid must stay all-equal everywhere, including the border.
        grid = np.full((4, 4), 100.0)
        np.testing.assert_allclose(convolve2d(grid, BOX_BLUR), grid)


class FilterTests(unittest.TestCase):
    def setUp(self):
        self.white = np.full((8, 8, 3), 255, dtype=np.uint8)
        self.half = np.zeros((8, 8, 3), dtype=np.uint8)
        self.half[:, 4:] = 255

    def test_blur_keeps_flat_image_flat(self):
        np.testing.assert_array_equal(box_blur(self.white), self.white)

    def test_sharpen_keeps_flat_image_flat(self):
        from filters import apply_kernel
        np.testing.assert_array_equal(apply_kernel(self.white, SHARPEN), self.white)

    def test_edges_are_zero_on_flat_image(self):
        self.assertEqual(int(edges(self.white).max()), 0)

    def test_edges_find_the_vertical_line(self):
        out = edges(self.half)
        self.assertGreater(int(out[:, 3:5].min()), 200)
        self.assertEqual(int(out[:, :2].max()), 0)
        self.assertEqual(int(out[:, 6:].max()), 0)

    def test_grayscale_of_pure_green_is_brighter_than_pure_blue(self):
        green = np.zeros((1, 1, 3), dtype=np.uint8)
        green[0, 0] = [0, 255, 0]
        blue = np.zeros((1, 1, 3), dtype=np.uint8)
        blue[0, 0] = [0, 0, 255]
        self.assertGreater(int(to_grayscale(green)[0, 0]), int(to_grayscale(blue)[0, 0]))

    def test_invert_twice_returns_original(self):
        np.testing.assert_array_equal(invert(invert(self.half)), self.half)

    def test_brightness_and_contrast_clip_to_valid_range(self):
        self.assertEqual(int(brightness(self.white).max()), 255)
        out = contrast(self.half, 5)
        self.assertEqual(int(out.min()), 0)
        self.assertEqual(int(out.max()), 255)

    def test_chain_applies_in_order(self):
        chained = apply_chain(self.half, ["gaussian", "edges"])
        self.assertEqual(chained.ndim, 2)

    def test_unknown_filter_is_rejected(self):
        with self.assertRaises(ValueError):
            apply_chain(self.white, ["nope"])


class ImageIOTests(unittest.TestCase):
    def test_save_load_round_trip_and_cli(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            src = os.path.join(tmp, "in.png")
            out = os.path.join(tmp, "out.png")
            img = np.zeros((10, 12, 3), dtype=np.uint8)
            img[:, 6:] = 255
            save_image(img, src)
            np.testing.assert_array_equal(load_image(src), img)
            self.assertEqual(cli.main([src, "--filter", "gaussian,edges", "--out", out, "--compare"]), 0)
            self.assertEqual(load_image(out).shape[0], 10)

    def test_missing_file_returns_error_code(self):
        self.assertEqual(cli.main(["does_not_exist.png", "--filter", "blur"]), 1)

    def test_side_by_side_width(self):
        a = np.zeros((5, 6, 3), dtype=np.uint8)
        b = np.zeros((5, 4), dtype=np.uint8)
        self.assertEqual(side_by_side(a, b, gap=2).shape, (5, 12, 3))


if __name__ == "__main__":
    unittest.main()
