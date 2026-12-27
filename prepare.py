import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

from threadpoolctl import threadpool_limits
from augment import balance
from data_io import inventory, split_originals, write_csv, open_rgb


def build_split(root, out, seed, groups=None):
    rows, audit = inventory(root, groups)
    write_csv(out / "audit.csv", audit, ["image_id", "status", "detail"])

    split_originals(rows, seed)
    write_csv(out / "originals.csv", rows)

    base = [
        dict(
            image_id=r["image_id"],
            parent_id=r["image_id"],
            group_id=r["group_id"],
            label=r["label"],
            plant=r["plant"],
            split=r["split"],
            operation="original",
            seed="",
        )
        for r in rows
    ]

    train = [r for r in rows if r["split"] == "train"]
    target = math.ceil(1.05 * max(Counter(r["label"] for r in train).values()))

    print(
        f"{len(rows)} оригиналов. Цель train: {target} изображений на класс.",
        flush=True,
    )

    added = balance(train, root, out / "augmented", seed + 1, target)
    manifest = base + added
    write_csv(out / "manifest.csv", manifest)

    return rows, audit, manifest


def extract_one(path, size):
    from vision import extract_features
    return extract_features(open_rgb(path), size)


def build_features(root, out, manifest, size, jobs):
    paths = [
        (root if r["operation"] == "original" else out / "augmented") / r["image_id"]
        for r in manifest
    ]
    features = []

    with threadpool_limits(limits=1), ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, (r, (f, method)) in enumerate(
            zip(manifest, pool.map(extract_one, paths, repeat(size), chunksize=12)), 1
        ):
            features.append(
                dict(
                    image_id=r["image_id"],
                    split=r["split"],
                    operation=r["operation"],
                    mask_method=method,
                    **{k: round(v, 8) for k, v in f.items()},
                    label=r["label"],
                )
            )
            if i % 1000 == 0:
                print(f"Признаки: {i}/{len(paths)}", flush=True)

    write_csv(out / "features.csv", features)

    return features
