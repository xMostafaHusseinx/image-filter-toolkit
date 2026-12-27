# Explaining this project (interview version)

## 30-second version
"I wrote a tool that applies photo filters like blur and edge detection. The core is a convolution function I wrote myself: a small grid of numbers slides over the image, and at each pixel it adds up the neighbours multiplied by the grid. Changing the numbers in the grid changes the effect. I tested it against a slow, obviously-correct loop version, and the NumPy version was over 100 times faster."

## Key ideas
1. **An image is a table of numbers.** 0 is black, 255 is white. Colour images have three tables (red, green, blue).
2. **Kernel**: the small grid. Blur = all equal. Sharpen = big centre, negative sides. Sobel = left side negative, right side positive, so it responds to brightness changes.
3. **Why edges work**: on a flat area, the left and right sides cancel out and the result is 0. On an edge, one side is bright and one is dark, so the result is large.
4. **Border handling**: pixels at the edge have no neighbours on one side, so the edge pixels are repeated outward ("edge padding").
5. **Speed**: the slow version visits every pixel (e.g. 65,000 pixels x 9). The fast version does 9 whole-image additions using shifted copies. Same answer, far fewer Python steps.
6. **Clipping**: results can go below 0 or above 255, so they are clamped.

## Likely questions
- *Why flip the kernel?* True convolution flips it. For symmetric kernels it makes no difference. For Sobel it only changes the sign, and the tool uses the magnitude.
- *How do you know it's correct?* A hand-calculated 3x3 example, the identity kernel returns the input unchanged, and the fast version is compared to the slow loop version on random data with a lopsided kernel.
- *Link to AI?* Convolutional neural networks use the same operation, but they learn the kernel numbers from data instead of having them fixed.
