import numpy as np

from imageio_utils import save_image


def make_sample(width=320, height=240):
    # A synthetic test picture: gradient sky, a sun, a house and some noise.
    # It has sharp edges and smooth areas, which makes every filter easy to see.
    img = np.zeros((height, width, 3), dtype=np.float64)

    for y in range(height):
        t = y / height
        img[y, :, 0] = 90 + 120 * t
        img[y, :, 1] = 150 + 80 * t
        img[y, :, 2] = 235 - 60 * t

    yy, xx = np.mgrid[0:height, 0:width]

    sun = (xx - 250) ** 2 + (yy - 55) ** 2 < 30 ** 2
    img[sun] = [255, 220, 60]

    img[150:height, :] = [70, 150, 70]

    img[110:190, 70:170] = [190, 80, 60]
    roof = (yy >= 70) & (yy < 110) & (xx >= 60 + (110 - yy)) & (xx < 180 - (110 - yy))
    img[roof] = [90, 50, 40]
    img[140:190, 105:135] = [60, 40, 30]
    img[125:145, 80:98] = [230, 240, 255]
    img[125:145, 142:160] = [230, 240, 255]

    # Fixed seed, so the sample is identical every time.
    rng = np.random.default_rng(7)
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    save_image(make_sample(), "sample.png")
    print("wrote sample.png")
