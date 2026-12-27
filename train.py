import argparse
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from data_io import data_root
from prepare import build_split, build_features
from experiment import run_models
from results import artifacts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "source", type=Path, help="leaves.zip или папка с подкаталогами классов"
    )
    p.add_argument("--out", type=Path, default=Path("run"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    p.add_argument("--size", type=int, default=160)
    p.add_argument(
        "--groups",
        type=Path,
        help="необязательный CSV image_id, group_id для известных ракурсов",
    )
    a = p.parse_args()

    if a.jobs < 1 or a.size < 32:
        p.error("--jobs должен быть ≥1 и --size ≥32.")

    target, source = a.out.resolve(), a.source.resolve()

    if source.is_dir() and source in (target, *target.parents):
        p.error("--out должен находиться вне папки исходных данных.")

    i = 1

    while target.exists():
        i += 1
        target = a.out.resolve().with_name(f"{a.out.name}_{i}")

    target.parent.mkdir(parents=True, exist_ok=True)

    with data_root(source) as root, TemporaryDirectory(
        prefix="leafcv-run-", dir=target.parent
    ) as tmp:
        out = Path(tmp) / "run"
        out.mkdir()

        rows, audit, manifest = build_split(root, out, a.seed, a.groups)
        features = build_features(root, out, manifest, a.size, a.jobs)
        metrics, preds = run_models(out, manifest, features, a.seed, a.jobs, a.size)

        artifacts(
            root,
            out,
            rows,
            audit,
            manifest,
            features,
            metrics,
            preds,
            a.seed,
            a.size,
            source,
        )
        
        shutil.rmtree(out / "augmented")
        (out / "classifier.joblib").unlink()
        out.rename(target)

    m = metrics["models"][metrics["winner"]]

    print(
        f"{metrics['winner']}, {m['group']}. Test accuracy {m['accuracy']:.2%}, macro-F1 {m['macro_f1']:.4f}."
    )
    print(f"Архив и таблицы: {target}")


if __name__ == "__main__":
    main()
