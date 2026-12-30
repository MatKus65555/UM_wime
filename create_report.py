import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmark import load_data, make_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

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

corr = pd.read_csv("results/correlations.csv", index_col=0)
def fig_correlation_heatmap(path_csv="results/correlations.csv",
                            path=f"{FIG_DIR}/03_heatmapa_korelacji.png"):
    """Wykres 3: macierz korelacji Pearsona 13 cech (development)."""
    corr = pd.read_csv(path_csv, index_col=0)

    fig, ax = plt.subplots(figsize=(9, 8))
    obraz = ax.imshow(corr, cmap="RdBu_r", vmin=____, vmax=____)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    fig.colorbar(obraz, ax=ax, label="Współczynnik korelacji Pearsona r")

    for i in range(len(corr)):           # liczby w komórkach
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def fig_correlation_heatmap(path_csv="results/correlations.csv",
                            path=f"{FIG_DIR}/03_heatmapa_korelacji.png"):
    """Wykres 3: macierz korelacji Pearsona 13 cech (development)."""
    corr = pd.read_csv(path_csv, index_col=0)

    fig, ax = plt.subplots(figsize=(9, 8))
    obraz = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    fig.colorbar(obraz, ax=ax, label="Współczynnik korelacji Pearsona r")

    for i in range(len(corr)):           # liczby w komórkach
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def fig_pca(X, y, dev_idx, path=f"{FIG_DIR}/04_pca_2d.png"):
    """Wykres 4: PCA 2D po standaryzacji, tylko do wizualizacji (development)."""
    X_dev = X.iloc[dev_idx]
    y_dev = y.iloc[dev_idx]

    X_std = StandardScaler().fit_transform(X_dev)   # każda cecha: średnia 0, SD 1
    pca = PCA(n_components=2)
    wsp = pca.fit_transform(X_std)                   # tablica 142 × 2: (PC1, PC2) każdej próbki
    var = pca.explained_variance_ratio_ * 100        # wyjaśniona wariancja w %

    fig, ax = plt.subplots(figsize=(7, 6))
    for k in [0, 1, 2]:
        maska = (y_dev == k).to_numpy()
        ax.scatter(wsp[maska, 0], wsp[maska, 1], label=f"klasa {k}", alpha=0.7)
    ax.set_xlabel(f"PC1 ({var[0]:.1f}% wariancji)")
    ax.set_ylabel(f"PC2 ({var[1]:.1f}% wariancji)")
    ax.legend(title="Klasa")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    X, y = load_data()
    dev_idx, test_idx = make_split(X, y)
    fig_class_distribution(y, dev_idx, test_idx)
    fig_feature_boxplots(X, y, dev_idx)
    fig_correlation_heatmap()
    fig_pca(X, y, dev_idx)