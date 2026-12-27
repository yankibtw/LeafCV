import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile
import joblib
import numpy as np
from data_io import open_rgb
from vision import extract_features, transformations


def predict(im, archive_path):
    with ZipFile(archive_path) as z:
        cfg = json.loads(z.read("settings.json"))
        if cfg["feature_version"] != 1:
            raise ValueError("Неподдерживаемая версия признаков.")
        model = joblib.load(io.BytesIO(z.read("classifier.joblib")))

    f, method = extract_features(im, cfg["size"])

    if f["shape_area_frac"] < 0.01:
        raise ValueError("Не удалось выделить лист на фотографии.")
    
    x = [[round(f[col], 8) for col in cfg["columns"]]]
    prob = model.predict_proba(x)[0]
    i = int(np.argmax(prob))
    return (
        dict(
            label=str(model.classes_[i]),
            confidence=float(prob[i]),
            mask_method=method,
            leaf_fraction=f["shape_area_frac"],
            damage_ratio=f["spot_damage"],
            scores={str(k): float(v) for k, v in zip(model.classes_, prob)},
        ),
        cfg,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--show", action="store_true")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()

    local_run = Path("run/model.zip")

    a.model = a.model or (
        local_run if local_run.is_file() else Path(__file__).with_name("model.zip")
    )

    if not a.model.is_file():
        p.error("Файл модели отсутствует. Укажите --model или выполните train.py.")
    try:
        im = open_rgb(a.image)
        result, cfg = predict(im, a.model)
    except (OSError, ValueError) as err:
        p.error(str(err))

    if a.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(
            f"Класс: {result['label']}\nУверенность модели: {result['confidence']:.2%}"
        )

    if a.out or a.show:
        if not a.show:
            import matplotlib
            matplotlib.use("Agg")
            
        from plots import NAMES, gallery

        steps = transformations(im, cfg["size"])
        label = NAMES.get(result["label"], result["label"])
        gallery(
            {
                "Фото": im,
                "Маска листа": steps["leaf_mask"],
                f"{label}\nОценка {result['confidence']:.1%}": steps["overlay"],
            },
            a.out,
            a.show,
        )


if __name__ == "__main__":
    main()
