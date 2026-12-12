import matplotlib.pyplot as plt
import numpy as np

from benchmark import load_data, make_split

FIG_DIR = "figures"


def fig_class_distribution(y, dev_idx, test_idx, path=f"{FIG_DIR}/01_rozklad_klas.png"):
    """Wykres 1: udział klas [%] w części development i test."""
    dev = y.iloc[dev_idx].value_counts(normalize=True).sort_index() * 100
    test = y.iloc[test_idx].value_counts(normalize=True).sort_index() * 100

    x = np.arange(3)          # pozycje grup na osi X: 0, 1, 2
    szer = 0.35               # szerokość jednego słupka
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - szer / 2, dev, szer, label=f"development (n={len(dev_idx)})")
    ax.bar(x + szer / 2, test, szer, label=f"test (n={len(test_idx)})")
    ax.set_xticks(x, ["klasa 0", "klasa 1", "klasa 2"])
    ax.set_xlabel("Klasa (odmiana winorośli)")
    ax.set_ylabel("Udział próbek [%]")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def fig_feature_boxplots(X, y, dev_idx, path=f"{FIG_DIR}/02_boxploty_cech.png"):
    """Wykres 2: rozkłady 13 cech w podziale na klasy (development)."""
    X_dev = X.iloc[dev_idx]
    y_dev = y.iloc[dev_idx]

    fig, axes = plt.subplots(4, 4, figsize=(14, 12))
    for ax, cecha in zip(axes.flat, X.columns):
        grupy = [X_dev.loc[y_dev == k, cecha] for k in [0, 1, 2]]
        ax.boxplot(grupy)
        ax.set_xticks([1, 2, 3], ["0", "1", "2"])
        ax.set_title(cecha, fontsize=10)

    for ax in axes.flat[len(X.columns):]:   # 16 pól, 13 cech: 3 puste pola
        ax.axis("off")

    fig.supxlabel("Klasa")
    fig.supylabel("Wartość cechy (jednostki oryginalne)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    X, y = load_data()
    dev_idx, test_idx = make_split(X, y)
    fig_class_distribution(y, dev_idx, test_idx)
    fig_feature_boxplots(X, y, dev_idx)