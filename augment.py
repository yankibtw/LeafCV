from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from data_io import open_rgb

METHODS = ("flip", "rotate", "skew", "shear", "crop", "distortion")


def augment(im, method, rng):
    if method == "flip":
        return ImageOps.mirror(im) if rng.random() < 0.5 else ImageOps.flip(im)
    
    w, h = im.size
    y, x = np.mgrid[-1 : 1 : complex(h), -1 : 1 : complex(w)].astype(np.float32)
    sign = rng.choice([-1, 1])

    if method == "rotate":
        angle = np.deg2rad(sign * rng.uniform(8, 24))
        u = np.cos(angle) * x - np.sin(angle) * y * h / w
        v = np.sin(angle) * x * w / h + np.cos(angle) * y
    elif method == "skew":
        z = 1 + sign * rng.uniform(0.07, 0.16) * x + rng.uniform(-0.06, 0.06) * y
        u, v = x / z, y / z
    elif method == "shear":
        u, v = x + sign * rng.uniform(0.08, 0.18) * y, y
    elif method == "crop":
        scale = rng.uniform(0.87, 0.96)
        dx, dy = rng.uniform(scale - 1, 1 - scale, 2)
        u, v = x * scale + dx, y * scale + dy
    elif method == "distortion":
        a, b = rng.uniform(0, 2 * np.pi, 2)
        u = x + 0.045 * np.sin(np.pi * y + a) * np.cos(0.5 * np.pi * x)
        v = y + 0.045 * np.sin(np.pi * x + b) * np.cos(0.5 * np.pi * y)
    else:
        raise ValueError(method)
    
    coords = [(v + 1) * (h - 1) / 2, (u + 1) * (w - 1) / 2]
    rgb = np.asarray(im)

    mapped = [
        ndi.map_coordinates(ch, coords, order=1, mode="reflect")
        for ch in rgb.transpose(2, 0, 1)
    ]
    return Image.fromarray(np.stack(mapped, axis=2))


def balance(rows, root, destination, seed, target, existing=None):
    rng = np.random.default_rng(seed)
    by_label = defaultdict(list)

    for r in rows:
        by_label[r["label"]].append(r)

    generated = []

    for label, originals in sorted(by_label.items()):
        order = rng.permutation(len(originals))
        for i in range((existing or {}).get(label, 0), target - len(originals)):
            src = originals[order[i % len(originals)]]
            rel = Path(src["image_id"])
            method = METHODS[(i + i // len(originals)) % len(METHODS)]
            suffix = i + 1
            saved = destination / rel.parent / f"{rel.stem}_{method}_{suffix:05d}.jpg"

            while saved.exists():
                suffix += 1
                saved = saved.with_name(f"{rel.stem}_{method}_{suffix:05d}.jpg")

            saved.parent.mkdir(parents=True, exist_ok=True)
            params_seed = int(rng.integers(0, 2**32))

            im = augment(
                open_rgb(root / rel), method, np.random.default_rng(params_seed)
            )
            
            im.save(saved, quality=94, subsampling=0)
            generated.append(
                dict(
                    image_id=saved.relative_to(destination).as_posix(),
                    parent_id=src["image_id"],
                    group_id=src["group_id"],
                    label=label,
                    plant=src["plant"],
                    split="train",
                    operation=method,
                    seed=params_seed,
                )
            )
    return generated
