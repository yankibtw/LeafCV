import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from augment import METHODS, augment, balance
from data_io import GENERATED, image_files, label_for, open_rgb


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("photos", nargs="*", type=Path)
    p.add_argument("--balance", type=Path, metavar="TRAIN_DIR")
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-show", action="store_true")
    a = p.parse_args()

    if bool(a.photos) == bool(a.balance):
        p.error("Укажите фотографии или --balance TRAIN_DIR.")

    if a.balance:
        root = a.balance.resolve()
        dest = a.out.resolve() if a.out else root

        if root in dest.parents:
            p.error("Для отдельного вывода укажите папку вне train.")

        rows, existing = [], Counter()

        for path in image_files(root, originals=False):
            plant, label = label_for(path, root)

            if GENERATED.search(path.stem):
                existing[label] += 1
            else:
                key = path.relative_to(root).as_posix()
                rows.append(dict(plant=plant, label=label, image_id=key, group_id=key))

        if not rows:
            p.error("Нет обучающих оригиналов.")

        if dest != root and dest.exists():
            for path in image_files(dest, originals=False):
                if GENERATED.search(path.stem):
                    existing[label_for(path, dest)[1]] += 1

        counts = Counter(r["label"] for r in rows)
        target = max((counts + existing).values())
        added = balance(rows, root, dest, a.seed, target, existing)

        print(f"Добавлено {len(added)}. По {target} изображений на класс.")
        return
    
    if a.no_show:
        import matplotlib

        matplotlib.use("Agg")
    from plots import gallery

    rng = np.random.default_rng(a.seed)
    for path in a.photos:
        im = open_rgb(path)

        target = (
            a.out / path.parent.name if a.out and len(a.photos) > 1 else a.out
        ) or path.parent

        target.mkdir(parents=True, exist_ok=True)
        items = {m: augment(im, m, rng) for m in METHODS}

        for m, v in items.items():
            v.save(target / f"{path.stem}_{m}{path.suffix}")
            
        gallery(items, show=not a.no_show)
        print(f"Шесть преобразований сохранены в {target}")


if __name__ == "__main__":
    main()
