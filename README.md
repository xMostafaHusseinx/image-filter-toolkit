# Image Filter Toolkit

A command-line tool that applies image filters (blur, sharpen, edge detection, emboss, grayscale and more) using a **convolution function written by hand with NumPy**. No OpenCV, no SciPy, no Pillow filters. Pillow is only used to open and save files.

![before and after](examples/before_after_edges.png)

## How it works

A filter slides a small grid of numbers (a kernel) over the image. At every pixel it multiplies the kernel by the pixels underneath, adds them up, and that sum is the new pixel. The kernel decides the effect:

| Filter | Kernel idea |
|---|---|
| `blur` | all values equal, so each pixel becomes the average of its neighbours |
| `gaussian` | centre weighted more than the sides, a softer blur |
| `sharpen` | big positive centre, negative sides, so edges are pushed apart |
| `edges` | two Sobel kernels (left-right and top-bottom), combined into edge strength |
| `emboss` | a diagonal kernel that makes the picture look carved |
| `gray`, `invert`, `brightness`, `contrast` | simple per-pixel math, no kernel |

Filters can be chained: `--filter gaussian,edges` blurs first to remove noise, then finds edges.

## Setup

```
pip install -r requirements.txt
python make_sample.py          # creates sample.png (or use your own photo)
```

## Usage

```
python main.py sample.png --filter edges --out result.png
python main.py sample.png --filter gaussian,edges --compare --out compare.png
python main.py photo.jpg --filter sharpen --out sharp.png
```

`--compare` saves the original and the result side by side.

## Speed

`benchmark.py` compares the plain-Python loop version with the NumPy version (loops over the 9 kernel cells instead of every pixel):

```
python benchmark.py
```

On the machine used while building this, the NumPy version was roughly 120-200x faster, and the gap grew with image size. Your numbers will differ.

## Tests

```
python -m unittest discover -s tests
```

18 tests cover: a hand-calculated convolution answer, the identity kernel, the fast version matching the slow reference version, border handling, flat images staying flat, edges found on a known picture, filter chaining, file save/load, and bad input.

## Limits

- Still images only (no video).
- 3x3 filters; larger odd-sized kernels work in the convolution function but no built-in filter uses them.
- Classic filters, not machine learning.
