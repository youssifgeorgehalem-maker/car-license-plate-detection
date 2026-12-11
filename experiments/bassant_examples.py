"""Hand-worked examples and NumPy-vs-library checks (Bassent's work package).

For every NumPy implementation in src/segmentation.py and src/morphology.py:
    1. a small patch is worked BY HAND (the expected answer is typed in this
       file, with the reasoning in the comments),
    2. the NumPy code must print the same values,
    3. the NumPy code is compared with OpenCV / SciPy with np.array_equal or
       the maximum absolute difference, on the patch and on random images.

Run from the repository root:
    python experiments/bassant_examples.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

# Make `src` importable when the script is run from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.morphology import (  # noqa: E402
    closing_numpy,
    dilate_numpy,
    erode_numpy,
    fill_holes_numpy,
    opening_numpy,
    structuring_element,
)
from src.segmentation import otsu_threshold_numpy, sobel_numpy  # noqa: E402


def parse(text):
    """Turn a multi-line string of 0/1 into a uint8 0/255 image."""

    rows = [list(map(int, line.split())) for line in text.strip().splitlines()]

    return np.array(rows, dtype=np.uint8) * 255


def show(title, image):
    """Print a binary image as 0/1 so it is easy to compare by eye."""

    print(f"{title}")
    for row in (image > 0).astype(int):
        print("   " + " ".join(str(value) for value in row))


def check(name, condition):
    """Print PASS/FAIL and stop the script if a check fails."""

    print(f"   [{'PASS' if condition else 'FAIL'}] {name}")

    if not condition:
        raise SystemExit(f"Check failed: {name}")


# --------------------------------------------------------------------------
# Example 1: erosion and opening
# --------------------------------------------------------------------------

def example_erosion_opening():
    """3x3 square with a one-pixel spike; 3x3 rectangular SE."""

    print("\n=== Example 1: erosion and opening (3x3 rect SE) ===")

    image = parse("""
        0 0 0 0 0
        0 1 1 1 0
        0 1 1 1 1
        0 1 1 1 0
        0 0 0 0 0
    """)
    kernel = structuring_element("rect", 3)

    # By hand: erosion keeps a pixel only if all 9 pixels around it are 1.
    #   (2,2): rows 1-3 x cols 1-3 are all 1            -> stays 1
    #   (2,3): its window needs (1,4)=0                 -> becomes 0
    #   every other pixel has a 0 inside its window     -> 0
    # Dilating that single pixel again gives the 3x3 block: the spike at
    # (2,4) is gone, so opening removed the thin structure.
    hand_erosion = parse("""
        0 0 0 0 0
        0 0 0 0 0
        0 0 1 0 0
        0 0 0 0 0
        0 0 0 0 0
    """)
    hand_opening = parse("""
        0 0 0 0 0
        0 1 1 1 0
        0 1 1 1 0
        0 1 1 1 0
        0 0 0 0 0
    """)

    show("input:", image)
    show("hand-worked erosion:", hand_erosion)
    show("NumPy erosion:", erode_numpy(image, kernel))
    show("hand-worked opening:", hand_opening)
    show("NumPy opening:", opening_numpy(image, kernel))

    check("NumPy erosion == hand", np.array_equal(
        erode_numpy(image, kernel), hand_erosion))
    check("NumPy erosion == cv2.erode", np.array_equal(
        erode_numpy(image, kernel), cv2.erode(image, kernel)))
    check("NumPy opening == hand", np.array_equal(
        opening_numpy(image, kernel), hand_opening))
    check("NumPy opening == cv2 MORPH_OPEN", np.array_equal(
        opening_numpy(image, kernel),
        cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)))


# --------------------------------------------------------------------------
# Example 2: dilation and closing
# --------------------------------------------------------------------------

def example_dilation_closing():
    """Two bars separated by a one-pixel gap; 3x3 rectangular SE."""

    print("\n=== Example 2: dilation and closing (3x3 rect SE) ===")

    image = parse("""
        0 0 0 0 0 0 0 0 0 0 0
        0 0 0 0 0 0 0 0 0 0 0
        0 0 1 1 1 0 1 1 1 0 0
        0 0 1 1 1 0 1 1 1 0 0
        0 0 1 1 1 0 1 1 1 0 0
        0 0 0 0 0 0 0 0 0 0 0
        0 0 0 0 0 0 0 0 0 0 0
    """)
    kernel = structuring_element("rect", 3)

    # By hand: dilation makes a pixel 1 if ANY pixel in its 3x3 window is 1.
    # The object grows by one pixel in every direction (rows 1-5, cols 1-9)
    # and the gap column 5 is covered by its two neighbours -> filled.
    hand_dilation = parse("""
        0 0 0 0 0 0 0 0 0 0 0
        0 1 1 1 1 1 1 1 1 1 0
        0 1 1 1 1 1 1 1 1 1 0
        0 1 1 1 1 1 1 1 1 1 0
        0 1 1 1 1 1 1 1 1 1 0
        0 1 1 1 1 1 1 1 1 1 0
        0 0 0 0 0 0 0 0 0 0 0
    """)
    # Erosion of that result shrinks it back by one pixel -> the bars are
    # now ONE connected block (the gap is closed), size unchanged.
    hand_closing = parse("""
        0 0 0 0 0 0 0 0 0 0 0
        0 0 0 0 0 0 0 0 0 0 0
        0 0 1 1 1 1 1 1 1 0 0
        0 0 1 1 1 1 1 1 1 0 0
        0 0 1 1 1 1 1 1 1 0 0
        0 0 0 0 0 0 0 0 0 0 0
        0 0 0 0 0 0 0 0 0 0 0
    """)

    show("input:", image)
    show("hand-worked dilation:", hand_dilation)
    show("NumPy dilation:", dilate_numpy(image, kernel))
    show("hand-worked closing:", hand_closing)
    show("NumPy closing:", closing_numpy(image, kernel))

    check("NumPy dilation == hand", np.array_equal(
        dilate_numpy(image, kernel), hand_dilation))
    check("NumPy dilation == cv2.dilate", np.array_equal(
        dilate_numpy(image, kernel), cv2.dilate(image, kernel)))
    check("NumPy closing == hand", np.array_equal(
        closing_numpy(image, kernel), hand_closing))
    check("NumPy closing == cv2 MORPH_CLOSE", np.array_equal(
        closing_numpy(image, kernel),
        cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)))


# --------------------------------------------------------------------------
# Example 3: Otsu threshold
# --------------------------------------------------------------------------

def example_otsu():
    """4x4 image with three gray levels: 50 (x8), 100 (x4), 200 (x4)."""

    print("\n=== Example 3: Otsu threshold ===")

    image = np.array([[50, 50, 50, 50],
                      [50, 50, 50, 50],
                      [100, 100, 100, 100],
                      [200, 200, 200, 200]], dtype=np.uint8)

    # By hand. N = 16 pixels, mean of the image mu_T = 100.
    #
    # t = 50  : class 0 = the eight 50s.  w0 = 8/16 = 0.5,
    #           cumulative mean = 8*50/16 = 25
    #           sigma_b^2 = (100*0.5 - 25)^2 / (0.5*0.5) = 625/0.25 = 2500
    # t = 100 : class 0 = 50s and 100s.   w0 = 12/16 = 0.75,
    #           cumulative mean = (400+400)/16 = 50
    #           sigma_b^2 = (100*0.75 - 50)^2 / (0.75*0.25) = 625/0.1875
    #                     = 3333.33
    # t = 200 : class 1 is empty -> not allowed.
    # t = 101..199 give the same value as t = 100 (no pixels in between),
    # and the first maximum is kept -> threshold = 100.
    hand_threshold = 100
    hand_variance = {50: 2500.0, 100: 625 / 0.1875}

    # The same numbers computed with the class-means formula
    # sigma_b^2 = w0 * w1 * (mu0 - mu1)^2 as a second hand check.
    mu0, mu1, w0, w1 = (400 + 400) / 12, 200.0, 0.75, 0.25
    print(f"   t=100: w0*w1*(mu0-mu1)^2 = {w0 * w1 * (mu0 - mu1) ** 2:.2f}")
    print(f"   hand values: {hand_variance}")

    threshold, binary = otsu_threshold_numpy(image)
    cv_threshold, cv_binary = cv2.threshold(
        image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    print(f"   NumPy threshold = {threshold}, OpenCV threshold = {cv_threshold}")
    show("NumPy binary (pixels > t are foreground):", binary)

    check("NumPy threshold == hand (100)", threshold == hand_threshold)
    check("NumPy threshold == OpenCV threshold", threshold == int(cv_threshold))
    check("NumPy binary == OpenCV binary", np.array_equal(binary, cv_binary))


# --------------------------------------------------------------------------
# Example 4: Sobel gradient
# --------------------------------------------------------------------------

def example_sobel():
    """5x5 patch with a vertical edge; reflect (101) border handling."""

    print("\n=== Example 4: Sobel gradient ===")

    row = [10, 10, 50, 90, 90]
    image = np.array([row] * 5, dtype=np.uint8)

    # Output size = (N - F + 2P) / S + 1 = (5 - 3 + 2) / 1 + 1 = 5, so the
    # gradient has the same size as the image (padding P = 1, stride S = 1).
    #
    # Sobel-x weights: columns (-1, 0, +1), rows weighted (1, 2, 1).
    # Centre pixel (2,2): each row of the window is [10 50 90]
    #     per row: -10 + 90 = 80 ; rows weighted 1+2+1 = 4  -> gx = 320
    # Pixel (2,1): window columns 0-2 = [10 10 50] -> 40 * 4 = 160
    # Pixel (2,3): window columns 2-4 = [50 90 90] -> 40 * 4 = 160
    # Pixel (2,0): column -1 is reflected to column 1 (value 10), so the
    #     window is [10 10 10] -> 0.   Pixel (2,4): window [90 90 90] -> 0.
    # All rows are identical, so gy = 0 everywhere.
    hand_gx_row = np.array([0, 160, 320, 160, 0], dtype=np.float64)

    gradient_x, gradient_y, magnitude = sobel_numpy(image)

    print("   hand gx (row 2):  ", hand_gx_row)
    print("   NumPy gx (row 2): ", gradient_x[2])

    check("NumPy gx row == hand", np.array_equal(gradient_x[2], hand_gx_row))
    check("gy is zero everywhere (hand)", not gradient_y.any())

    cv_gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    cv_gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    cv_mag = cv2.magnitude(cv_gx, cv_gy)

    difference = max(
        np.abs(gradient_x - cv_gx).max(),
        np.abs(gradient_y - cv_gy).max(),
        np.abs(magnitude - cv_mag).max(),
    )
    print(f"   max |NumPy - OpenCV| = {difference}")
    check("NumPy Sobel == cv2.Sobel (max diff < 1e-3)", difference < 1e-3)


# --------------------------------------------------------------------------
# Example 5: hole filling
# --------------------------------------------------------------------------

def example_fill_holes():
    """A closed ring (has a hole) and a 'C' shape (open, so no hole)."""

    print("\n=== Example 5: hole filling ===")

    image = parse("""
        0 0 0 0 0 0 0 0 0 0 0 0 0 0
        0 1 1 1 1 1 0 0 1 1 1 1 1 0
        0 1 0 0 0 1 0 0 1 0 0 0 0 0
        0 1 0 1 0 1 0 0 1 0 0 0 0 0
        0 1 0 0 0 1 0 0 1 0 0 0 0 0
        0 1 1 1 1 1 0 0 1 1 1 1 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0
    """)

    # By hand: start from the background pixels on the image border and
    # flood the background (4-connected). Everything reached is "outside".
    #  - Left ring: its inside (rows 2-4, cols 2-4) cannot be reached ->
    #    it is a hole -> filled with 1 (including the single 1 in the middle).
    #  - Right "C": its inside is connected to the border through the gap
    #    on the right, so it IS reached -> not a hole -> unchanged.
    hand_result = parse("""
        0 0 0 0 0 0 0 0 0 0 0 0 0 0
        0 1 1 1 1 1 0 0 1 1 1 1 1 0
        0 1 1 1 1 1 0 0 1 0 0 0 0 0
        0 1 1 1 1 1 0 0 1 0 0 0 0 0
        0 1 1 1 1 1 0 0 1 0 0 0 0 0
        0 1 1 1 1 1 0 0 1 1 1 1 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0
    """)

    result = fill_holes_numpy(image)
    scipy_result = ndimage.binary_fill_holes(image > 0).astype(np.uint8) * 255

    show("input:", image)
    show("hand-worked result:", hand_result)
    show("NumPy result:", result)

    check("NumPy fill_holes == hand", np.array_equal(result, hand_result))
    check("NumPy fill_holes == scipy binary_fill_holes",
          np.array_equal(result, scipy_result))


# --------------------------------------------------------------------------
# Random-image checks (beyond the tiny hand examples)
# --------------------------------------------------------------------------

def random_image_checks(seed=42, count=20):
    """Compare every NumPy function with the library on random images."""

    print("\n=== Random-image checks (seed=%d, %d images) ===" % (seed, count))

    rng = np.random.default_rng(seed)
    shapes = ["rect", "ellipse", "cross"]
    sizes = [(3, 3), (5, 5), (9, 3), (17, 5)]

    for _ in range(count):
        noise = rng.integers(0, 256, (60, 80), dtype=np.uint8)
        gray = cv2.GaussianBlur(noise, (5, 5), 0)
        binary = ((gray > 110) * 255).astype(np.uint8)

        threshold, otsu_binary = otsu_threshold_numpy(gray)
        cv_threshold, cv_binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        assert threshold == int(cv_threshold)
        assert np.array_equal(otsu_binary, cv_binary)

        gx, gy, magnitude = sobel_numpy(gray)
        cv_gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        cv_gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        assert np.abs(gx - cv_gx).max() < 1e-3
        assert np.abs(gy - cv_gy).max() < 1e-3

        for shape in shapes:
            for width, height in sizes:
                kernel = structuring_element(shape, width, height)
                assert np.array_equal(
                    erode_numpy(binary, kernel), cv2.erode(binary, kernel))
                assert np.array_equal(
                    dilate_numpy(binary, kernel), cv2.dilate(binary, kernel))

        assert np.array_equal(
            fill_holes_numpy(binary),
            ndimage.binary_fill_holes(binary > 0).astype(np.uint8) * 255)

    print("   [PASS] Otsu, Sobel, erosion, dilation (3 shapes x 4 sizes) and")
    print("          hole filling match OpenCV / SciPy on all random images")


if __name__ == "__main__":
    print("Border handling: Sobel uses reflection (BORDER_REFLECT_101);")
    print("erosion treats outside as foreground, dilation as background.")

    example_erosion_opening()
    example_dilation_closing()
    example_otsu()
    example_sobel()
    example_fill_holes()
    random_image_checks()

    print("\nAll hand-worked examples and library checks passed.")
