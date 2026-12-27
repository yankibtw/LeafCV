import argparse
from pathlib import Path
from data_io import image_files, open_rgb
from vision import transformations


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", nargs="?", type=Path)
    p.add_argument("-src", "--src", type=Path)
    p.add_argument("-dst", "--out", type=Path)
    p.add_argument("-mask", "--mask", action="store_true", help="только маска листа")
    p.add_argument("--no-show", action="store_true")
    a = p.parse_args()
    root = a.src or a.path
    if not root or not root.exists() or (a.src and a.path):
        p.error("Передайте один существующий путь.")
    if a.no_show or root.is_dir():
        import matplotlib

        matplotlib.use("Agg")
    from plots import gallery

    dest = a.out
    if root.is_dir():
        dest = dest or root.with_name(root.name + "_processed")
        if root.resolve() in (dest.resolve(), *dest.resolve().parents):
            p.error("Каталог результатов должен находиться вне исходного каталога.")
        files = image_files(root, originals=False)
    else:
        files = [root]
    if not files:
        p.error("Нет фотографий.")
    for path in files:
        items = transformations(open_rgb(path))
        if a.mask:
            items = {"leaf_mask": items["leaf_mask"]}
        if dest:
            folder = dest / path.relative_to(root) if root.is_dir() else dest
            folder.mkdir(parents=True, exist_ok=True)
            for k, v in items.items():
                v.save(folder / f"{k}.png")
        if root.is_file():
            gallery(items, show=not a.no_show)
    print(f"Обработано фотографий: {len(files)}")


if __name__ == "__main__":
    main()
