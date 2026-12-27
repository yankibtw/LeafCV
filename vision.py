import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, QhullError

SIZE = 160
N8 = np.ones((3, 3), dtype=bool)
LUT = np.arange(256, dtype=np.float32) / 255
LUT = np.where(LUT <= 0.04045, LUT / 12.92, ((LUT + 0.055) / 1.055) ** 2.4)


def resize(im, size=SIZE):
    w, h = im.size
    k = size / max(w, h)
    return im.resize(
        (max(12, round(w * k)), max(12, round(h * k))), Image.Resampling.BILINEAR
    )


def largest(mask):
    labels, n = ndi.label(mask, N8)

    if not n:
        return np.zeros_like(mask)

    return labels == (1 + np.bincount(labels.ravel())[1:].argmax())


def leaf_mask(rgb):
    r, g, b = rgb.transpose(2, 0, 1)
    rim = np.r_[rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]

    rim_gb = np.median(rim[:, 1] - rim[:, 2])
    threshold = np.clip(rim_gb + 0.035, 0.025, 0.12)

    colored = ((g - b > threshold) & (g - r > -0.10)) | (
        (g - r > 0.045) & (g - b > 0.008)
    )
    warm = (r - b > max(0.13, threshold + 0.06)) & (g - b > 0.025)

    candidate = ndi.binary_closing(colored | warm, N8, iterations=2, border_value=0)
    mask = ndi.binary_fill_holes(largest(candidate))
    method = "chroma"

    if mask.mean() < 0.045:
        bg = np.median(rim, axis=0)
        d = np.max(abs(rgb - bg), axis=2)
        cutoff = max(0.085, float(np.quantile(np.max(abs(rim - bg), axis=1), 0.70)))
        fallback = ndi.binary_fill_holes(
            largest(ndi.binary_closing(d > cutoff, N8, iterations=2))
        )

        if fallback.sum() > mask.sum():
            mask, method = fallback, "border_distance"

    return mask, method


def segment(im, size=SIZE):
    im = resize(im, size)
    rgb8 = np.asarray(im)
    rgb = rgb8.astype(np.float32) / 255

    hsv = np.asarray(im.convert("HSV"), dtype=np.float32) / 255
    gray = np.asarray(im.convert("L"), dtype=np.float32) / 255

    mask, method = leaf_mask(rgb)
    h, s, v = hsv.transpose(2, 0, 1)
    r, g, b = rgb.transpose(2, 0, 1)

    weights = ndi.gaussian_filter(mask.astype(np.float32), 3)
    local = ndi.gaussian_filter(gray * mask, 3) / np.maximum(weights, 0.0001)
    dark_limit = 0.58 * np.median(v[mask]) if mask.any() else 0

    warm = (h < 0.16) & (s > 0.21) & (r > 0.98 * g)
    dark = (v < dark_limit) & (gray < local - 0.032)
    brown = (r > 1.035 * g) & (r > b + 0.025) & (s > 0.14)

    labels, n = ndi.label(mask & (warm | dark | brown), N8)
    areas = np.bincount(labels.ravel(), minlength=n + 1)

    keep = areas >= max(4, round(mask.sum() * 0.00020))
    keep[0] = False

    return im, rgb8, rgb, hsv, gray, mask, keep[labels], method


def crofton(mask):
    p = np.pad(mask, 1)
    h = np.count_nonzero(p[:, 1:] != p[:, :-1])
    v = np.count_nonzero(p[1:] != p[:-1])

    d1 = np.count_nonzero(p[1:, 1:] != p[:-1, :-1])
    d2 = np.count_nonzero(p[1:, :-1] != p[:-1, 1:])

    return np.pi / 8 * (h + v + (d1 + d2) / np.sqrt(2))


def shape_features(mask):
    yy, xx = np.where(mask)
    area = len(xx)
    p = crofton(mask)

    w = int(xx.max() - xx.min() + 1) if area else 1
    h = int(yy.max() - yy.min() + 1) if area else 1

    solidity, elongation = 0.0, 0.0

    if area >= 4:
        y, x = np.where(mask & ~ndi.binary_erosion(mask))

        try:
            hull = ConvexHull(np.column_stack((x, y)))
            solidity = min(1.0, area / (hull.volume + 0.5 * hull.area + 1))
        except QhullError:
            pass

        eig = np.linalg.eigvalsh(np.cov(xx, yy))
        elongation = np.sqrt(max(eig[0], 0) / max(eig[1], 0.0001))

    return dict(
        shape_area_frac=area / mask.size,
        shape_perim_norm=p / np.sqrt(max(area, 1)),
        shape_aspect=w / h,
        shape_extent=area / (w * h),
        shape_solidity=solidity,
        shape_round=4 * np.pi * area / max(p * p, 1),
        shape_minor_major=elongation,
    )


def lesion_features(mask, spots, rgb, hsv):
    labels, n = ndi.label(spots, N8)
    areas = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    area = max(mask.sum(), 1)

    edge_band = mask & ~ndi.binary_erosion(
        mask, iterations=max(2, round(np.sqrt(area) * 0.065))
    )
    edge_ids = np.unique(labels[edge_band & spots])

    f = dict(
        spot_damage=spots.sum() / area,
        spot_count=n,
        spot_density=1000 * n / area,
        spot_mean_frac=areas.mean() / area if n else 0,
        spot_max_frac=areas.max() / area if n else 0,
        spot_edge_frac=len(edge_ids) / max(n, 1),
    )

    for name, ch in zip(
        ("r", "g", "b", "h", "s", "v"),
        [*rgb.transpose(2, 0, 1), *hsv.transpose(2, 0, 1)],
    ):
        values = ch[spots]
        f[f"spot_{name}_mean"] = values.mean() if len(values) else 0
        f[f"spot_{name}_sd"] = values.std() if len(values) else 0

    return f


def color_features(rgb8, rgb, hsv, mask):
    pixels = rgb[mask]
    h, s, v = hsv[mask].T if pixels.size else np.zeros((3, 1))

    if not pixels.size:
        pixels = np.zeros((1, 3), dtype=np.float32)

    lin = LUT[rgb8[mask]] if mask.any() else np.zeros((1, 3), dtype=np.float32)

    xyz = lin @ np.array(
        [
            [0.4124564, 0.2126729, 0.0193339],
            [0.3575761, 0.7151522, 0.1191920],
            [0.1804375, 0.0721750, 0.9503041],
        ],
        dtype=np.float32,
    )

    xyz /= np.array([0.95047, 1, 1.08883], dtype=np.float32)

    fx, fy, fz = np.where(
        xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29
    ).T
    exg = 2 * pixels[:, 1] - pixels[:, 0] - pixels[:, 2]

    values = np.column_stack(
        (pixels, s, v, 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz), exg)
    )
    names = ("r", "g", "b", "s", "v", "lab_l", "lab_a", "lab_b", "exg")
    stats = [
        values.mean(axis=0),
        values.std(axis=0),
        *np.quantile(values, [0.1, 0.5, 0.9], axis=0),
    ]

    f = {
        f"col_{ch}_{metric}": float(val)
        for metric, vals in zip(("mean", "sd", "q10", "q50", "q90"), stats)
        for ch, val in zip(names, vals)
    }

    f.update(
        col_h_sin=np.sin(2 * np.pi * h).mean(), col_h_cos=np.cos(2 * np.pi * h).mean()
    )

    for name, vec, bins in (("h", h, 24), ("s", s, 8), ("v", v, 8)):
        hist = np.bincount(
            np.minimum((vec * bins).astype(int), bins - 1), minlength=bins
        ) / len(vec)
        f.update({f"col_{name}_bin{i:02d}": val for i, val in enumerate(hist)})

    return f


def texture_features(gray, mask):
    result = {}
    quant = np.minimum((16 * gray).astype(np.int32), 15)
    levels = np.arange(16)
    delta2 = (levels[:, None] - levels[None, :]) ** 2

    for d in (1, 3):
        counts = np.zeros((16, 16), dtype=np.float64)

        for dy, dx in ((0, d), (d, 0), (d, d), (d, -d)):
            h, w = mask.shape
            a = np.s_[max(0, -dy) : min(h, h - dy), max(0, -dx) : min(w, w - dx)]
            b = np.s_[max(0, dy) : min(h, h + dy), max(0, dx) : min(w, w + dx)]
            inside = mask[a] & mask[b]
            keys = 16 * quant[a][inside] + quant[b][inside]
            counts += np.bincount(keys, minlength=256).reshape(16, 16)

        counts += counts.T.copy()
        p = counts / max(counts.sum(), 1)
        mean = (p.sum(axis=0) * levels).sum()
        dev = levels - mean
        var = (p.sum(axis=0) * dev**2).sum()
        result.update(
            {
                f"tex_glcm{d}_{key}": val
                for key, val in dict(
                    contrast=(p * delta2).sum(),
                    homogeneity=(p / (1 + delta2)).sum(),
                    energy=np.sqrt((p * p).sum()),
                    correlation=(
                        (p * (dev[:, None] * dev)).sum() / var if var > 0 else 0
                    ),
                ).items()
            }
        )
    center = gray[1:-1, 1:-1]
    h, w = center.shape
    neighbors = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    bits = np.stack([gray[y : y + h, x : x + w] >= center for y, x in neighbors])
    changes = (bits != np.roll(bits, 1, axis=0)).sum(axis=0)
    codes = np.where(changes <= 2, bits.sum(axis=0), 9)
    interior = ndi.binary_erosion(mask, N8)
    hist = np.bincount(codes[interior[1:-1, 1:-1]], minlength=10)
    result.update({f"tex_lbp{i}": v for i, v in enumerate(hist / max(hist.sum(), 1))})
    gradient = np.hypot(ndi.sobel(gray, axis=0), ndi.sobel(gray, axis=1)) / 8
    grad = gradient[interior]
    if not grad.size:
        grad = np.zeros(1)
    result.update(
        tex_sobel_mean=grad.mean(),
        tex_sobel_q90=np.quantile(grad, 0.9),
        tex_edge_frac=np.mean(grad > 0.06),
    )
    for sigma in (1, 3, 7):
        weights = ndi.gaussian_filter(mask.astype(np.float32), sigma)
        avg = ndi.gaussian_filter(gray * mask, sigma) / np.maximum(weights, 0.0001)
        high = np.abs(gray - avg)[mask]
        result[f"tex_residual{sigma}_mean"] = high.mean() if high.size else 0
        result[f"tex_residual{sigma}_q90"] = np.quantile(high, 0.9) if high.size else 0
    return result


def extract_features(im, size=SIZE):
    _, rgb8, rgb, hsv, gray, mask, spots, method = segment(im, size)
    f = color_features(rgb8, rgb, hsv, mask)
    f.update(shape_features(mask))
    f.update(lesion_features(mask, spots, rgb, hsv))
    f.update(texture_features(gray, mask))
    return {k: float(v) for k, v in f.items()}, method


def transformations(im, size=SIZE):
    im, rgb8, _, _, gray, mask, spots, _ = segment(im, size)
    mag = np.hypot(ndi.sobel(gray, axis=0), ndi.sobel(gray, axis=1)) / 8
    overlay = rgb8.copy()
    overlay[mask & ~ndi.binary_erosion(mask, N8)] = (32, 220, 220)
    overlay[spots] = 0.40 * overlay[spots] + 0.60 * np.array([248, 75, 38])

    def bw(m):
        return Image.fromarray(m.astype(np.uint8) * 255)

    return {
        "resize": im,
        "blur": im.filter(ImageFilter.GaussianBlur(1.4)),
        "contrast": ImageEnhance.Contrast(im).enhance(1.45),
        "threshold": bw(gray > gray.mean()),
        "leaf_mask": bw(mask),
        "roi": Image.fromarray(np.where(mask[..., None], rgb8, 255).astype(np.uint8)),
        "edges": bw((mag > 0.06) & mask),
        "lesion_mask": bw(spots),
        "overlay": Image.fromarray(overlay),
    }
