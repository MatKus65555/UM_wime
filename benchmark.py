from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

RANDOM_STATE = 42 # zapewnia powtarzalnosc losowania
CV_SEED = 2026
TEST_SIZE = 0.2 #odsiewa do zbioru testowego 20% danych żeby model był sprawdzany na innym zbiorze, takim, ktory widzi pierwszy raz

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import pandas as pd

def load_data():
    """ Wczytuje zbiór Wine. Zwraca X (cechy) i y (klasy) """
    data = load_wine(as_frame=True)
    X = data['data']
    y = data['target']
    return X, y

def make_split(X, y):
    """Dzieli dane na development i test. Zwraca indeksy obu części."""
    indeksy = list(range(len(X)))
    dev_idx, test_idx = train_test_split(
        indeksy,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    return dev_idx, test_idx

def save_split(dev_idx, test_idx, path="results/splits.csv"):
    """Zapisuje przynależność każdej próbki do development lub testu."""
    splits = pd.DataFrame({
        "sample_id": list(dev_idx) + list(test_idx),
        "set": ["dev"] * len(dev_idx) + ["test"] * len(test_idx),
    })
    splits = splits.sort_values("sample_id")
    splits.to_csv(path, index=False)
    return splits

def check_data(X, y):
    """Kontrola jakości danych na całym zbiorze."""
    braki = X.isna().sum().sum()
    duplikaty = X.duplicated().sum()
    klasy = y.value_counts().sort_index().tolist()

    print("Brakujące wartości:", braki)
    print("Identyczne wiersze:", duplikaty)
    print("Liczebności klas:", klasy)
    return braki, duplikaty, klasy

def describe_dev(X, dev_idx, path="results/data_stats.csv"):
    X_dev = X.iloc[dev_idx]
    stats = X_dev.describe().T
    stats.to_csv(path)
    return stats

def correlations_dev(X, dev_idx, path="results/correlations.csv"):
    X_dev = X.iloc[dev_idx]
    corr = X_dev.corr()
    corr.to_csv(path)
    return corr

def make_outer_cv():
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=CV_SEED)


if __name__ == "__main__":
    X, y = load_data()
    print(X.shape, y.shape)
    check_data(X, y)

    dev_idx, test_idx = make_split(X, y)
    print(len(dev_idx), len(test_idx))
    print(y.iloc[dev_idx].value_counts().sort_index().tolist())
    print(y.iloc[test_idx].value_counts().sort_index().tolist())

    splits = save_split(dev_idx, test_idx)
    print(splits.head())
    print(splits["set"].value_counts())

    stats = describe_dev(X, dev_idx)
    print(stats.round(2))

    corr = correlations_dev(X, dev_idx)
    print(corr.round(2).to_string())

    X_dev, y_dev = X.iloc[dev_idx], y.iloc[dev_idx]
    cv = make_outer_cv()

    for nr, (tr, val) in enumerate(cv.split(X_dev, y_dev)):
        print("fold", nr, "trening:", len(tr), "walidacja:", len(val))

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    wyniki = cross_validate(pipe, X_dev, y_dev, cv=cv, scoring="f1_macro")
    f1 = pd.Series(wyniki["test_score"])
    print("F1 w foldach:", f1.round(3).tolist())
    print("średnia:", round(f1.mean(), 4), " SD:", round(f1.std(), 4))
