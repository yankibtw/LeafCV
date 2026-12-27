from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import numpy as np

NAMES = {
    "Apple_Black_rot": "Яблоня · чёрная гниль",
    "Apple_healthy": "Яблоня · здоровый лист",
    "Apple_rust": "Яблоня · ржавчина",
    "Apple_scab": "Яблоня · парша",
    "Grape_Black_rot": "Виноград · чёрная гниль",
    "Grape_Esca": "Виноград · эска",
    "Grape_healthy": "Виноград · здоровый лист",
    "Grape_spot": "Виноград · пятнистость",
}
OPS = dict(
    original="Исходное фото",
    flip="Отражение",
    rotate="Поворот",
    skew="Перспектива",
    shear="Сдвиг",
    crop="Кадрирование",
    distortion="Деформация",
    resize="Масштаб",
    blur="Размытие",
    contrast="Контраст",
    threshold="Порог яркости",
    leaf_mask="Маска листа",
    roi="Лист без фона",
    edges="Границы",
    lesion_mask="Маска пятен",
    overlay="Наложение",
)
COLORS = [
    "#257c67",
    "#e7a249",
    "#697eb1",
    "#b86450",
    "#8ba964",
    "#87639c",
    "#6799a0",
    "#a48b56",
]


def savefig(fig, path=None, show=False):
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            path, dpi=145, bbox_inches="tight", facecolor="white", pad_inches=0.18
        )
    if show:
        plt.show()
    plt.close(fig)


def gallery(items, path=None, show=False, columns=3):
    nr = (len(items) + columns - 1) // columns
    fig, axes = plt.subplots(
        nr,
        columns,
        figsize=(2.65 * columns, 2.85 * nr),
        squeeze=False,
        layout="constrained",
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, (name, im) in zip(axes.flat, items.items()):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(OPS.get(name, name), fontsize=10)
    savefig(fig, path, show)


def distributions(rows, folder, show=False):
    by_plant = defaultdict(Counter)
    for r in rows:
        by_plant[r["plant"]][r["label"]] += 1
    for plant, counts in sorted(by_plant.items()):
        labels, values = zip(*sorted(counts.items()))
        short = [NAMES.get(s, s).split(" · ")[-1] for s in labels]
        colors = [COLORS[i % len(COLORS)] for i in range(len(values))]
        fig, ax = plt.subplots(figsize=(6.3, 4), layout="constrained")
        ax.pie(
            values,
            labels=short,
            colors=colors,
            startangle=90,
            autopct="%1.1f%%",
            textprops={"fontsize": 9},
            wedgeprops={"linewidth": 1.5, "edgecolor": "white"},
        )
        ax.set_title(f"{plant} · доли классов (n = {sum(values)})")
        savefig(fig, folder / f"{plant}_pie.png", show)
        fig, ax = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
        bars = ax.barh(short, values, color=colors)
        ax.bar_label(bars, padding=4)
        ax.set_xlim(0, max(values) * 1.17)
        ax.set_xlabel("Количество фотографий")
        ax.set_title(f"{plant} · количество фотографий по классам")
        ax.spines[["right", "top"]].set_visible(False)
        savefig(fig, folder / f"{plant}_bar.png", show)


def matrix_figure(matrix, labels, title, path):
    fig, ax = plt.subplots(figsize=(8, 6.6), layout="constrained")
    mat = np.array(matrix)
    ratios = mat / np.maximum(mat.sum(1, keepdims=True), 1)
    ax.imshow(ratios, vmin=0, vmax=1, cmap="BuGn")
    for i, j in np.ndindex(mat.shape):
        ax.text(
            j,
            i,
            str(mat[i, j]),
            ha="center",
            va="center",
            fontsize=9,
            color="white" if ratios[i, j] > 0.66 else "#16382f",
        )
    ax.set_xticks(range(len(labels)), labels, rotation=38, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    ax.set_title(title)
    savefig(fig, path)
