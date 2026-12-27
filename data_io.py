import csv
import hashlib
import re
import shutil
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
GENERATED = re.compile(r"_(flip|rotate|skew|shear|crop|distortion)(?:_\d+)?$", re.I)


def open_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def image_files(root, originals=True):
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
        and not any(
            s.startswith(".") or s == "__MACOSX" for s in p.relative_to(root).parts
        )
        and not (originals and GENERATED.search(p.stem))
    )


@contextmanager
def data_root(source):
    source = Path(source).resolve()

    if source.is_dir():
        yield source
        return
    
    if not source.is_file() or source.suffix.lower() != ".zip":
        raise ValueError(f"Нужна папка изображений или ZIP: {source}")
    
    with TemporaryDirectory(prefix="leafcv-") as tmp, ZipFile(source) as archive:
        root = Path(tmp)

        for item in archive.infolist():
            member = PurePosixPath(item.filename.replace("\\", "/"))

            if (
                member.is_absolute()
                or ".." in member.parts
                or any(":" in p for p in member.parts)
            ):
                raise ValueError(f"Некорректный путь в архиве: {item.filename}")
            
            if member.suffix.lower() in EXTENSIONS and not item.is_dir():
                target = root.joinpath(*member.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(item) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

        yield root


def label_for(path, root):
    label = path.parent.name

    if path.parent == root:
        raise ValueError(f"Нужны подкаталоги классов. Файл в корне: {path.name}")
    
    prefix = re.split(r"[_\s-]+", label, maxsplit=1)[0]
    parent = path.parent.parent

    if prefix.casefold() in ("apple", "grape"):
        return prefix, label
    
    plant = parent.name if parent != root else root.name

    if parent != root or root.name.casefold() in ("apple", "grape"):
        label = f"{plant}_{label}"

    return plant, label


def write_csv(path, rows, columns=None):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def fingerprints(im):
    exact = hashlib.sha256(
        f"{im.width}x{im.height}:".encode() + im.tobytes()
    ).hexdigest()

    thumb = np.asarray(im.resize((16, 16), Image.Resampling.BOX), dtype=np.int16)
    gray = np.asarray(im.convert("L").resize((16, 16), Image.Resampling.BOX))
    best = None

    for k in range(4):
        g, t = np.rot90(gray, k), np.rot90(thumb, k)
        for a, b in ((g, t), (g[:, ::-1], t[:, ::-1])):
            small = a[::2, :].astype(np.int16)
            bits = small[:, 1::2] > small[:, ::2]
            key = int.from_bytes(np.packbits(bits).tobytes(), "big")

            if best is None or key < best[0]:
                best = (key, b.copy())

    return exact, *best


def inventory(root, known_groups=None):
    rows, audit = [], []
    groups = {}

    if known_groups:
        for r in read_csv(Path(known_groups)):
            key, group = r["image_id"].replace("\\", "/"), r["group_id"].strip()

            if not group or (key in groups and group != groups[key]):
                raise ValueError(f"Некорректная группа: {key}")
            
            groups[key] = group

    buckets, representatives, exacts = defaultdict(list), [], {}
    parents, supplied, conflicted, seen = [], {}, set(), set()

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def link(a, b):
        a, b = find(a), find(b)
        parents[max(a, b)] = min(a, b)

    for path in image_files(root):
        keypath = path.relative_to(root).as_posix()
        seen.add(keypath)
        plant, label = label_for(path, root)

        try:
            im = open_rgb(path)
            if min(im.size) < 12:
                raise ValueError("Размер меньше 12 пикселей")
            sha, key, thumb = fingerprints(im)
        except (OSError, ValueError, Image.DecompressionBombError) as err:
            audit.append(dict(image_id=keypath, status="unreadable", detail=str(err)))
            continue
        
        if sha in exacts:
            idx = exacts[sha]

            if rows[idx]["label"] != label:
                conflicted.add(idx)
            audit.append(
                dict(
                    image_id=keypath,
                    status="exact_duplicate",
                    detail=rows[idx]["image_id"],
                )
            )
        else:
            idx = len(rows)
            parents.append(idx)
            exacts[sha] = idx
            blocks = [(i, (key >> (16 * i)) & 65535) for i in range(4)]

            for j in {j for block in blocks for j in buckets[block]}:
                h, other = representatives[j]

                if (key ^ h).bit_count() <= 3 and np.abs(thumb - other).mean() <= 4:
                    link(idx, j)
                    audit.append(
                        dict(
                            image_id=keypath,
                            status="near_group",
                            detail=rows[j]["image_id"],
                        )
                    )
            for block in blocks:
                buckets[block].append(idx)
            representatives.append((key, thumb))
            rows.append(
                dict(
                    image_id=keypath,
                    plant=plant,
                    label=label,
                    width=im.width,
                    height=im.height,
                    format=path.suffix.lower(),
                    sha256=sha,
                )
            )

        if keypath in groups:
            given = groups[keypath]

            if given in supplied:
                link(idx, supplied[given])
            else:
                supplied[given] = idx

    if set(groups) - seen:
        raise ValueError(f"Путь в groups.csv отсутствует: {min(set(groups)-seen)}")
    
    labels = defaultdict(set)
    for i, r in enumerate(rows):
        labels[find(i)].add(r["label"])

    bad = {find(i) for i in conflicted} | {g for g, v in labels.items() if len(v) > 1}
    clean = []

    for i, r in enumerate(rows):
        g = find(i)
        if g in bad:
            audit.append(
                dict(
                    image_id=r["image_id"],
                    status="label_conflict",
                    detail=rows[g]["image_id"],
                )
            )
        else:
            r["group_id"] = rows[g]["image_id"]
            clean.append(r)

    if not clean:
        raise ValueError("Нет пригодных изображений в каталогах классов.")
    return clean, audit


def split_originals(rows, seed):
    rng = np.random.default_rng(seed)
    classes = defaultdict(set)

    for r in rows:
        classes[r["label"]].add(r["group_id"])

    if len(classes) < 2:
        raise ValueError("Нужны хотя бы два класса.")
    
    assignment = {}

    for label, groups in sorted(classes.items()):
        groups = rng.permutation(sorted(groups)).tolist()
        n = len(groups)

        if n < 4:
            raise ValueError(
                f"Класс {label}: нужны ≥4 независимых группы для проверки и калибровки."
            )
        
        held = min(max(1, round(0.15 * n)), (n - 2) // 2)

        for i, g in enumerate(groups):
            assignment[g] = "test" if i < held else "val" if i < 2 * held else "train"

    for r in rows:
        r["split"] = assignment[r["group_id"]]
        
    return rows
