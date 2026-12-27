import argparse
from pathlib import Path
from collections import Counter
from data_io import data_root, image_files, label_for, open_rgb, write_csv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, default=Path("distribution"))
    p.add_argument("--no-show", action="store_true")
    a = p.parse_args()

    if a.no_show:
        import matplotlib

        matplotlib.use("Agg")
        
    from plots import distributions

    rows, bad = [], []
    with data_root(a.source) as root:
        target = a.out.resolve()
        for path in image_files(root, originals=False):
            if root in target.parents and target in path.parents:
                continue
            if target == root == path.parent and path.stem.endswith(("_bar", "_pie")):
                continue
            plant, label = label_for(path, root)
            try:
                im = open_rgb(path)
                rows.append(
                    dict(
                        plant=plant,
                        label=label,
                        width=im.width,
                        height=im.height,
                        format=path.suffix.lower(),
                    )
                )
            except (OSError, ValueError) as err:
                bad.append(
                    dict(image_id=path.relative_to(root).as_posix(), detail=str(err))
                )
    if not rows:
        p.error("Нет читаемых фотографий в подкаталогах классов.")
    distributions(rows, a.out, not a.no_show)
    counts = Counter(tuple(r.values()) for r in rows)
    write_csv(
        a.out / "distribution.csv",
        [dict(zip(rows[0], k), count=v) for k, v in sorted(counts.items())],
    )
    write_csv(a.out / "unreadable.csv", bad, ["image_id", "detail"])
    for k, n in sorted(Counter(r["label"] for r in rows).items()):
        print(f"{k:20s} {n:5d}")
    print(f"Всего: {len(rows)}. Ошибок: {len(bad)}. Каталог: {a.out}")


if __name__ == "__main__":
    main()
