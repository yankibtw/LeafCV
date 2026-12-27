import json
from collections import Counter
import joblib
import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report, 
    confusion_matrix,
    f1_score
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from data_io import write_csv

GROUPS = {
    "A": ("col_",),
    "B": ("col_", "shape_"),
    "C": ("col_", "shape_", "spot_"),
    "D": ("col_", "shape_", "spot_", "tex_"),
}


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def calibration_folds(train, seed):
    labels_by_group = {r["group_id"]: r["label"] for r in train}
    gids = sorted(labels_by_group)

    labels = [labels_by_group[g] for g in gids]

    folds = StratifiedKFold(
        n_splits=min(3, min(Counter(labels).values())), shuffle=True, random_state=seed
    )

    result = []
    for _, val in folds.split(gids, labels):
        held = {gids[i] for i in val}
        fit = [i for i, r in enumerate(train) if r["group_id"] not in held]

        cal = [
            i
            for i, r in enumerate(train)
            if r["group_id"] in held and r["operation"] == "original"
        ]

        result.append((np.array(fit), np.array(cal)))

    return result


def scores(y, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
    }


def run_models(out, manifest, features, seed, jobs, size):
    y = np.array([r["label"] for r in manifest])

    train = np.array([r["split"] == "train" for r in manifest])
    train_orig = train & np.array([r["operation"] == "original" for r in manifest])

    val = np.array([r["split"] == "val" for r in manifest])
    test = np.array([r["split"] == "test" for r in manifest])

    classes = sorted(set(y))
    folds = calibration_folds([r for r, k in zip(manifest, train) if k], seed)
    results, best = [], {}

    for group, prefixes in GROUPS.items():
        cols = [k for k in features[0] if k.startswith(prefixes)]
        x = np.array([[f[k] for k in cols] for f in features], dtype=np.float64)

        models = {
            "SVM": CalibratedClassifierCV(
                make_pipeline(StandardScaler(), SVC(C=6, kernel="rbf", cache_size=400)),
                method="sigmoid",
                cv=folds,
                ensemble=True,
                n_jobs=1,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=220, min_samples_leaf=1, random_state=seed, n_jobs=jobs
            ),
        }

        for name, model in models.items():
            model.fit(x[train], y[train])
            val_pred = model.predict(x[val])

            vs = scores(y[val], val_pred)
            ts = scores(y[train_orig], model.predict(x[train_orig]))

            results.append(
                dict(
                    group=group,
                    model=name,
                    n_features=len(cols),
                    train_accuracy=ts["accuracy"],
                    train_macro_f1=ts["macro_f1"],
                    val_accuracy=vs["accuracy"],
                    val_macro_f1=vs["macro_f1"],
                )
            )

            rank = (vs["macro_f1"], vs["accuracy"], -len(cols))

            if name not in best or rank > best[name][0]:
                best[name] = (
                    rank,
                    group,
                    cols,
                    model,
                    confusion_matrix(y[val], val_pred, labels=classes).tolist(),
                )
            print(
                f"{name}, {group}: val accuracy {vs['accuracy']:.4f}, macro-F1 {vs['macro_f1']:.4f}",
                flush=True,
            )

        (out / "validation.csv", results)

    winner = max(best, key=lambda n: best[n][0])
    finals, test_rows = {}, []

    for name, (_, group, cols, model, val_cm) in best.items():
        xt = np.array(
            [[f[k] for k in cols] for i, f in enumerate(features) if test[i]],
            dtype=np.float64,
        )

        prob = model.predict_proba(xt)
        prediction = model.classes_[prob.argmax(axis=1)]
        truth = y[test]
        
        finals[name] = dict(
            group=group,
            n_features=len(cols),
            **scores(truth, prediction),
            val_confusion=val_cm,
            confusion=confusion_matrix(truth, prediction, labels=classes).tolist(),
            class_report=classification_report(
                truth, prediction, labels=classes, output_dict=True, zero_division=0
            ),
        )

        if name == winner:
            joblib.dump(model, out / "classifier.joblib", compress=3)
            write_json(
                out / "settings.json",
                dict(
                    model=name,
                    group=group,
                    columns=cols,
                    classes=classes,
                    size=size,
                    seed=seed,
                    sklearn_version=sklearn_version,
                    feature_version=1,
                ),
            )
            for i, p, v in zip(np.flatnonzero(test), prediction, prob):
                r = manifest[i]
                test_rows.append(
                    dict(
                        image_id=r["image_id"],
                        label=r["label"],
                        predicted=str(p),
                        confidence=float(v.max()),
                        damage=float(features[i]["spot_damage"]),
                        spots=float(features[i]["spot_count"]),
                        area=float(features[i]["shape_area_frac"]),
                    )
                )

    write_csv(out / "test_predictions.csv", test_rows)
    metrics = dict(winner=winner, classes=classes, models=finals, validation=results)
    write_json(out / "metrics.json", metrics)
    return metrics, test_rows
