from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.utils import all_estimators
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.model_selection import ParameterGrid

RANDOM_STATE = 42 # zapewnia powtarzalnosc losowania
CV_SEED = 2026
TEST_SIZE = 0.2 #odsiewa do zbioru testowego 20% danych żeby model był sprawdzany na innym zbiorze, takim, ktory widzi pierwszy raz
INNER_CV_SEED = 404   # ziarno wewnętrznej CV (strojenie); wybór własny

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import pandas as pd

WYKLUCZONE = {
    "ClassifierChain": "Zadanie wieloetykietowe; Wine ma jedną etykietę.",
    "MultiOutputClassifier": "Wiele zmiennych docelowych; Wine ma jedną.",
    "FixedThresholdClassifier": "Próg klasyfikacji binarnej; Wine ma trzy klasy.",
    "TunedThresholdClassifierCV": "Optymalizacja progu binarnego; Wine ma trzy klasy.",
    "LogisticRegressionCV": "Wewnętrzny dobór C; odpowiednik Pipeline + GridSearchCV.",
    "RidgeClassifierCV": "Wewnętrzny dobór alfa; odpowiednik Pipeline + GridSearchCV.",
}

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

def make_inner_cv():
    """Wewnętrzna CV (strojenie): 3 foldy z przemieszaniem."""
    return StratifiedKFold(n_splits=3, shuffle=True, random_state=INNER_CV_SEED)

def make_pipe(model, scale):
    """Pipeline: opcjonalnie StandardScaler, potem model."""
    if scale:
        return Pipeline([("scaler", StandardScaler()), ("model", model)])
    return Pipeline([("model", model)])


def make_configs():
    """Konfiguracje turnieju: nazwa, estymator, preprocessing, Pipeline (bazowy), siatka."""
    return [
        {"name": "Dummy_most_frequent", "estimator": "DummyClassifier", "preprocessing": "brak",
         "pipe": make_pipe(DummyClassifier(strategy="most_frequent"), scale=False),
         "grid": {}},
        {"name": "LogisticRegression", "estimator": "LogisticRegression", "preprocessing": "StandardScaler",
         "pipe": make_pipe(LogisticRegression(max_iter=1000), scale=True),
         "grid": {"model__C": [0.01, 0.1, 1, 10]}},
        {"name": "KNN", "estimator": "KNeighborsClassifier", "preprocessing": "StandardScaler",
         "pipe": make_pipe(KNeighborsClassifier(), scale=True),
         "grid": {"model__n_neighbors": [3, 5, 9], "model__weights": ["uniform", "distance"]}},
        {"name": "DecisionTree", "estimator": "DecisionTreeClassifier", "preprocessing": "brak",
         "pipe": make_pipe(DecisionTreeClassifier(random_state=RANDOM_STATE), scale=False),
         "grid": {"model__max_depth": [2, 4, None], "model__min_samples_leaf": [1, 3]}},
        {"name": "SVC_rbf", "estimator": "SVC", "preprocessing": "StandardScaler",
         "pipe": make_pipe(SVC(kernel="rbf"), scale=True),
         "grid": {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01]}},
    ]

def build_registry(path="results/registry.csv"):
    """Rejestr wszystkich klas klasyfikatorów scikit-learn ze statusem."""
    wiersze = []
    for nazwa, klasa in all_estimators(type_filter="classifier"):
        if nazwa in WYKLUCZONE:
            wiersze.append({"klasa": nazwa, "status": "poza rankingiem",
                            "uzasadnienie": WYKLUCZONE[nazwa]})
        else:
            wiersze.append({"klasa": nazwa, "status": "przetestowana",
                            "uzasadnienie": ""})
    rejestr = pd.DataFrame(wiersze)
    rejestr.to_csv(path, index=False)
    return rejestr

def make_pipe(model, scale):
    """Pipeline: opcjonalnie StandardScaler, potem model."""
    if scale:
        return Pipeline([("scaler", StandardScaler()), ("model", model)])
    return Pipeline([("model", model)])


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

    # strojenie C wewnątrz każdego zewnętrznego foldu
    siatka = {"model__C": [0.01, 0.1, 1, 10]}
    grid = GridSearchCV(pipe, siatka, cv=make_inner_cv(), scoring="f1_macro")
    wyniki_t = cross_validate(grid, X_dev, y_dev, cv=cv, scoring="f1_macro",
                              return_estimator=True)
    f1_t = pd.Series(wyniki_t["test_score"])
    print("F1 strojone:", f1_t.round(3).tolist())
    print("średnia:", round(f1_t.mean(), 4), " SD:", round(f1_t.std(), 4))
    print("wybrane C:", [g.best_params_["model__C"] for g in wyniki_t["estimator"]])

    rejestr = build_registry()
    print(len(rejestr))
    print(rejestr["status"].value_counts())

    configs = make_configs()
    for c in configs:
        print(c["name"], "|", c["preprocessing"], "| kandydaci:", len(ParameterGrid(c["grid"])))
