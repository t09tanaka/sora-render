"""Image IO, display transform and quality metrics shared by the benchmark scripts.

numpy and the standard library only: this module is also imported by Blender's Python.
Every renderer's linear output goes through the same AgX transform here, so differences in the
comparison come from rendering, not from display pipelines.
"""

import struct
import zlib

import numpy as np

PSNR_CAP_DB = 99.0
SSIM_WINDOW = 11
TILE = 64

# Mirrors include/sora/shared/tonemap.h (column vectors there, columns here).
_AGX_IN = np.array([[0.842479062253094, 0.0784335999999992, 0.0792237451477643],
                    [0.0423282422610123, 0.878468636469772, 0.0791661274605434],
                    [0.0423756549057051, 0.0784336, 0.879142973793104]], np.float32)
_AGX_OUT = np.array([[1.19687900512017, -0.0980208811401368, -0.0990297440797205],
                     [-0.0528968517574562, 1.15190312990417, -0.0989611768448433],
                     [-0.0529716355144438, -0.0980434501171241, 1.15107367264116]], np.float32)


def load_hdr(path, width, height):
    """Raw float32 RGB, row 0 at the top."""
    data = np.fromfile(path, "<f4")
    if data.size != width * height * 3:
        raise ValueError(f"{path}: expected {width}x{height}x3 floats, found {data.size}")
    return data.reshape(height, width, 3)


def save_hdr(path, image):
    np.ascontiguousarray(image, "<f4").tofile(path)


def tonemap_agx(linear, exposure_ev=0.0):
    """Linear Rec. 709 radiance to display-encoded values in [0, 1]."""
    c = np.nan_to_num(np.asarray(linear, np.float32), nan=0.0, posinf=1e10, neginf=0.0) * np.float32(2.0 ** exposure_ev)
    v = c @ _AGX_IN.T
    min_ev, max_ev = -12.47393, 4.026069
    x = (np.clip(np.log2(np.maximum(v, 1e-10)), min_ev, max_ev) - min_ev) / (max_ev - min_ev)
    x2 = x * x
    x4 = x2 * x2
    y = (15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232)
    return np.clip(y.astype(np.float32) @ _AGX_OUT.T, 0.0, 1.0)


def to_u8(display):
    return (np.clip(display, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def write_png(path, rgb8):
    height, width, channels = rgb8.shape
    assert channels == 3 and rgb8.dtype == np.uint8

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    rows = b"".join(b"\x00" + rgb8[y].tobytes() for y in range(height))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                + chunk(b"sRGB", b"\x00") + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b""))


def luma(rgb):
    return rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def invalid_counts(linear):
    return int(np.isnan(linear).sum()), int(np.isinf(linear).sum())


def mse(display, reference):
    return float(np.mean((display.astype(np.float64) - reference.astype(np.float64)) ** 2))


def psnr_from_mse(value):
    """Average MSE, not dB, over frames: a mean of decibels hides one broken frame behind good ones."""
    return PSNR_CAP_DB if value <= 0.0 else min(PSNR_CAP_DB, -10.0 * float(np.log10(value)))


def psnr_db(display, reference):
    """Over all RGB values of the display-encoded images."""
    return psnr_from_mse(mse(display, reference))


def rel_mse(linear, reference, epsilon=1e-2):
    """Mean of (x - ref)^2 / (ref^2 + epsilon) on linear radiance."""
    x = linear.astype(np.float64)
    r = reference.astype(np.float64)
    return float(np.mean((x - r) ** 2 / (r ** 2 + epsilon)))


def _gaussian_valid(image, sigma=1.5, radius=5):
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()
    n = len(kernel)
    rows = sum(w * image[i:image.shape[0] - n + 1 + i, :] for i, w in enumerate(kernel))
    return sum(w * rows[:, i:rows.shape[1] - n + 1 + i] for i, w in enumerate(kernel))


def ssim(display, reference):
    """Wang et al. 2004 on display luma: 11x11 Gaussian window, sigma 1.5, data range 1."""
    a = luma(display).astype(np.float64)
    b = luma(reference).astype(np.float64)
    if min(a.shape) < SSIM_WINDOW:
        raise ValueError(f"SSIM needs at least {SSIM_WINDOW}x{SSIM_WINDOW} pixels, got {a.shape[1]}x{a.shape[0]}")
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_a, mu_b = _gaussian_valid(a), _gaussian_valid(b)
    var_a = _gaussian_valid(a * a) - mu_a * mu_a
    var_b = _gaussian_valid(b * b) - mu_b * mu_b
    cov = _gaussian_valid(a * b) - mu_a * mu_b
    value = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return float(value.mean())


def temporal_changes(displays, references):
    """RMS change of the error from each frame to the next: (luma, worst RGB channel) per transition.

    Subtracting each frame's reference cancels real scene motion; what is left is noise and
    artifacts that change between frames, at every spatial frequency (boiling blotches count).
    The RGB value sees colour boiling at constant luma, which the luma value cannot.
    """
    if len(displays) != len(references) or len(displays) < 2:
        raise ValueError("temporal flicker needs two or more matching frames")
    luma_rms, rgb_rms = [], []
    previous = None
    for display, reference in zip(displays, references):
        error = display.astype(np.float64) - reference
        if previous is not None:
            change = error - previous
            luma_rms.append(float(np.sqrt(np.mean(luma(change) ** 2))))
            rgb_rms.append(float(np.sqrt(np.mean(change ** 2, axis=(0, 1)).max())))
        previous = error
    return luma_rms, rgb_rms


def tile_means(values, tile=TILE):
    """Mean of a 2D array per tile; ceil(H / tile) x ceil(W / tile), partial edge tiles included."""
    rows, columns = (np.arange(0, n, tile) for n in values.shape)
    sums = np.add.reduceat(np.add.reduceat(values, rows, axis=0), columns, axis=1)
    counts = np.outer(np.diff(np.append(rows, values.shape[0])), np.diff(np.append(columns, values.shape[1])))
    return sums / counts


def tile_mse(display, reference):
    return tile_means(np.mean((display.astype(np.float64) - reference) ** 2, axis=-1))


def tile_gradient_mse(display, reference):
    """Squared error of the neighbour differences per tile: lost, invented or misplaced detail.

    A residual, not an energy ratio, so noise cannot stand in for the detail a blur removed.
    """
    error = display.astype(np.float64) - reference  # differences are linear
    squared = np.zeros(error.shape[:2])
    squared[:, 1:] += np.mean(np.diff(error, axis=1) ** 2, axis=-1)
    squared[1:, :] += np.mean(np.diff(error, axis=0) ** 2, axis=-1)
    return tile_means(squared)


def mean_rgb_ratio(linear, reference):
    """Per-channel mean radiance over the reference's. Summed in float64: float32 drifts."""
    x = linear.mean(axis=(0, 1), dtype=np.float64)
    r = reference.mean(axis=(0, 1), dtype=np.float64)
    return x / np.maximum(r, 1e-6)


def band_bias(linear, reference, edges):
    """Signed relative bias of the mean radiance, (bands, RGB), banded by the reference's luma.

    A band the reference has no pixels in reads 0, so a NaN always means invalid input.
    """
    brightness = luma(reference)
    result = np.zeros((len(edges) - 1, 3))
    for i, (low, high) in enumerate(zip(edges, edges[1:])):
        mask = (brightness >= low) & (brightness < high)
        if mask.any():
            r = reference[mask].mean(axis=0, dtype=np.float64)
            result[i] = (linear[mask].mean(axis=0, dtype=np.float64) - r) / np.maximum(r, 1e-4)
    return result
