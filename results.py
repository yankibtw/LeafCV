import sklearn
import scipy
from vision import transformations
from plots import distributions, gallery, matrix_figure, savefig
from experiment import write_json
from data_io import image_files, label_for, open_rgb, write_csv
from augment import METHODS, augment
from PIL import __version__ as pillow_version
import numpy as np
import matplotlib.pyplot as plt
import hashlib
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import matplotlib

matplotlib.use("Agg")


def typical_errors(predictions):
    pairs = defaultdict(list)

    for r in predictions:
        if r["label"] != r["predicted"]:
            pairs[(r["label"], r["predicted"])].append(r)

    ordered = []
    for _, cases in sorted(pairs.items(), key=lambda item: (-len(item[1]), item[0])):
        median = np.median([float(c["confidence"]) for c in cases])
        cases.sort(key=lambda c: (abs(float(c["confidence"]) - median), c["image_id"]))
        ordered.append([dict(c, pair_count=len(cases)) for c in cases])

    result = []
    while any(ordered) and len(result) < 5:
        for cases in ordered:
            if cases and len(result) < 5:
                result.append(cases.pop(0))

    return result


def examples_of_masks(rows, features):
    f = {r["image_id"]: r for r in features if r["operation"] == "original"}
    pools = defaultdict(list)

    for r in rows:
        if r["split"] == "train":
            pools[r["label"]].append(r)

    names = [
        s for s in ("Apple_healthy", "Apple_rust", "Grape_Black_rot") if s in pools
    ]
    names += [s for s in sorted(pools) if s not in names]
    chosen = []

    for name in names[:3]:
        pool = sorted(
            pools[name],
            key=lambda r: (float(f[r["image_id"]]["spot_damage"]), r["image_id"]),
        )
        chosen.append(pool[len(pool) // 2])

    if len(chosen) < 3:
        used = {r["image_id"] for r in chosen}
        chosen += [
            r for r in rows if r["split"] == "train" and r["image_id"] not in used
        ][: 3 - len(chosen)]

    return chosen


def artifacts(
    root, out, rows, audit, manifest, features, metrics, predictions, seed, size, source
):
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    bad = {r["image_id"] for r in audit if r["status"] == "unreadable"}
    raw = []

    for path in image_files(root):
        if path.relative_to(root).as_posix() not in bad:
            plant, label = label_for(path, root)
            raw.append(dict(plant=plant, label=label))

    distributions(raw, figs)
    labels = metrics["classes"]

    for name, m in metrics["models"].items():
        stem = name.lower().replace(" ", "_")
        for key, title in [("confusion", "Test"), ("val_confusion", "Validation")]:
            matrix_figure(
                m[key],
                labels,
                f"{title} · {name} · группа {m['group']}",
                figs / f"{stem}_{key}.png",
            )

    chosen = examples_of_masks(rows, features)
    cols = ["resize", "leaf_mask", "lesion_mask", "overlay"]
    titles = ["Исходное фото", "Маска листа", "Маска пятен", "Наложение"]

    fig, axes = plt.subplots(
        len(chosen),
        4,
        figsize=(8.8, 2.38 * len(chosen)),
        squeeze=False,
        layout="constrained",
    )

    samples = []
    for i, r in enumerate(chosen):
        folder = figs / "samples" / f"sample_{i + 1}"
        folder.mkdir(parents=True, exist_ok=True)

        im = open_rgb(root / r["image_id"])
        steps = transformations(im, size)

        for j, (op, title) in enumerate(zip(cols, titles)):
            steps[op].save(folder / f"{op}.png")
            ax = axes[i, j]
            ax.imshow(steps[op], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(title, fontsize=11)
            if j == 0:
                ax.set_ylabel(r["label"], fontsize=8)

        samples.append(
            dict(
                label=r["label"],
                image_id=r["image_id"],
                folder=folder.relative_to(out).as_posix(),
            )
        )

    savefig(fig, figs / "mask_examples.png")

    sample = chosen[1] if len(chosen) > 1 else chosen[0]
    im = open_rgb(root / sample["image_id"])

    steps = transformations(im, size)
    gallery(steps, figs / "transformations.png")

    rng = np.random.default_rng(seed)
    variants = {m: augment(im, m, rng) for m in METHODS}

    gallery(variants, figs / "augmentations.png")
    for folder, views in [("steps", steps), ("six", variants)]:
        path = figs / folder
        path.mkdir(exist_ok=True)
        for op, img in views.items():
            img.save(path / f"{op}.png")

    errors = typical_errors(predictions)

    for i, r in enumerate(errors, 1):
        folder = figs / "errors"
        folder.mkdir(exist_ok=True)

        im = open_rgb(root / r["image_id"])
        im.save(folder / f"{i}_photo.png")
        transformations(im, size)["overlay"].save(folder / f"{i}_overlay.png")

    write_csv(
        out / "error_examples.csv",
        errors,
        [
            "image_id",
            "label",
            "predicted",
            "confidence",
            "damage",
            "spots",
            "area",
            "pair_count",
        ],
    )
    demo = next(
        (
            r
            for r in predictions
            if r["label"] == sample["label"] and r["predicted"] == r["label"]
        ),
        predictions[0],
    )

    d = out / "demo"
    d.mkdir(exist_ok=True)

    name = "leaf" + Path(demo["image_id"]).suffix.lower()
    shutil.copyfile(root / demo["image_id"], d / name)
    write_json(d / "source.json", dict(**demo, file=name))
    transformations(open_rgb(d / name), size)["overlay"].save(d / "overlay.png")

    added = [r for r in manifest if r["operation"] != "original"]
    before = Counter(r["label"] for r in rows if r["split"] == "train")
    after = before + Counter(r["label"] for r in added)

    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.1, 4.1), layout="constrained")
    ax.barh(
        y - 0.18,
        [before[n] for n in labels],
        0.36,
        label="Оригиналы train",
        color="#97bcb2",
    )
    ax.barh(
        y + 0.18,
        [after[n] for n in labels],
        0.36,
        label="После аугментации",
        color="#257c67",
    )
    ax.set_yticks(y, labels, fontsize=8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    ax.set_xlabel("Количество изображений")
    savefig(fig, figs / "train_balance.png")

    orig = [r for r in features if r["operation"] == "original"]
    groups = {
        prefix: sum(k.startswith(prefix) for k in features[0])
        for prefix in ("col_", "shape_", "spot_", "tex_")
    }
    meta = dict(
        source=Path(source).name,
        seed=seed,
        size=size,
        count_input=len(raw) + len(bad),
        usable_originals=len(rows),
        audit=dict(Counter(r["status"] for r in audit)),
        groups=len({r["group_id"] for r in rows}),
        raw_by_class=dict(Counter(r["label"] for r in raw)),
        splits=dict(Counter(r["split"] for r in rows)),
        train_by_class={
            label: {
                part: sum(r["label"] == label and r["split"] == part for r in rows)
                for part in ["train", "val", "test"]
            }
            for label in labels
        },
        train_augmented=len(added),
        train_total=sum(after.values()),
        train_target=max(after.values()),
        features_count=sum(groups.values()),
        feature_groups=groups,
        formats=dict(Counter(r["format"] for r in rows)),
        resolutions=dict(Counter(f"{r['width']}x{r['height']}" for r in rows)),
        segmentation=dict(Counter(r["mask_method"] for r in orig)),
        small_masks=sum(float(r["shape_area_frac"]) < 0.05 for r in orig),
        samples=samples,
        illustrated_image=sample["image_id"],
        errors=sum(r["label"] != r["predicted"] for r in predictions),
        demo=demo,
        versions=dict(
            python=sys.version.split()[0],
            numpy=np.__version__,
            scipy=scipy.__version__,
            sklearn=sklearn.__version__,
            pillow=pillow_version,
        ),
    )
    if Path(source).is_file():
        with Path(source).open("rb") as f:
            meta["source_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()

    write_json(out / "run.json", meta)
    write_json(out / "classes.json", labels)
    
    with ZipFile(out / "model.zip", "w") as archive:
        for name in (
            "classifier.joblib",
            "settings.json",
            "classes.json",
            "manifest.csv",
            "originals.csv",
            "run.json",
            "metrics.json",
        ):
            archive.write(out / name, name, compress_type=ZIP_DEFLATED)
        for folder in (out / "augmented", figs / "samples", figs / "steps"):
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(out), compress_type=ZIP_STORED)
    return meta
