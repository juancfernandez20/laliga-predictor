from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from feature_engineering import cargar_historial, generar_dataset_modelado, MAPA_TARGET

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data" / "raw"
MODEL_DIR = BASE / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODELS_DIR = Path(__file__).resolve().parent / "models"
metrics_report = {}

for nombre_modelo, modelo in modelos_entrenados.items():
    y_pred = modelo.predict(X_val)
    y_proba = modelo.predict_proba(X_val)

    metrics_report[nombre_modelo] = {
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "f1_weighted": float(f1_score(y_val, y_pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_val, y_pred, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y_val, y_proba)),
    }

(MODELS_DIR / "metrics.json").write_text(
    json.dumps(metrics_report, indent=2),
    encoding="utf-8",
)


def obtener_modelos():
    # Parámetros tomados de la celda de evaluación de probabilidades del notebook.
    return {
        "Regresión Logística": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=0.0001, solver="saga",
                class_weight="balanced", max_iter=2000, random_state=42
            )),
        ]),
        "SVC (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(
                kernel="rbf", C=1, gamma=0.005, class_weight="balanced",
                probability=True, random_state=42
            )),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=2000, max_depth=15, min_samples_leaf=18,
                max_features="sqrt", class_weight="balanced_subsample",
                random_state=42, n_jobs=-1
            )),
        ]),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("selector", SelectKBest(score_func=f_classif, k=60)),
            ("clf", KNeighborsClassifier(
                n_neighbors=18, weights="distance", metric="cosine", n_jobs=-1
            )),
        ]),
        "Árbol de Decisión": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", DecisionTreeClassifier(
                criterion="entropy", max_depth=4, min_samples_leaf=50,
                max_features=0.5, ccp_alpha=0.0, class_weight="balanced",
                random_state=42
            )),
        ]),
    }


def main():
    print("Cargando CSV de Primera y Segunda División...")
    timeline = cargar_historial(str(DATA_DIR))
    dataset = generar_dataset_modelado(timeline, fecha_corte="2023-08-01")

    # Mismo encoder para local y visitante. Los nombres se ordenan para fijar
    # un mapeo reproducible que también usa la aplicación.
    equipos = sorted(set(dataset["HomeTeam"]) | set(dataset["AwayTeam"]))
    encoder = LabelEncoder()
    encoder.fit(equipos)

    dataset["HomeTeam_Code"] = encoder.transform(dataset["HomeTeam"])
    dataset["AwayTeam_Code"] = encoder.transform(dataset["AwayTeam"])
    dataset["Target"] = dataset["FTR"].map(MAPA_TARGET)

    no_predictoras = ["Date_dt", "HomeTeam", "AwayTeam", "FTR", "Target"]
    X = dataset.drop(columns=no_predictoras).copy()
    y = dataset["Target"].astype(int)

    if X.shape[1] != 117:
        raise ValueError(
            f"Se esperaban 117 variables predictoras según el notebook; "
            f"se generaron {X.shape[1]}. Revisa feature_engineering.py."
        )
    if X.isna().any().any():
        nulos = X.isna().sum()
        raise ValueError(
            "Hay valores faltantes en las variables predictoras. "
            "El notebook esperaba un conjunto sin nulos tras integrar SP2. "
            f"Columnas afectadas: {nulos[nulos > 0].to_dict()}"
        )
    if set(y.unique()) != {0, 1, 2}:
        raise ValueError("El conjunto de entrenamiento no contiene las tres clases H/D/A.")

    joblib.dump(timeline, MODEL_DIR / "timeline.joblib")
    joblib.dump(encoder, MODEL_DIR / "team_encoder.joblib")
    joblib.dump(list(X.columns), MODEL_DIR / "feature_columns.joblib")

    modelos = obtener_modelos()
    for nombre, modelo in modelos.items():
        print(f"Entrenando {nombre}...")
        modelo.fit(X, y)
        slug = {
            "Regresión Logística": "logistic_regression",
            "SVC (RBF)": "svc",
            "Random Forest": "random_forest",
            "KNN": "knn",
            "Árbol de Decisión": "decision_tree",
        }[nombre]
        joblib.dump(modelo, MODEL_DIR / f"{slug}.joblib")

    metadata = {
        "n_partidos": int(len(dataset)),
        "n_features": int(X.shape[1]),
        "fecha_min": str(dataset["Date_dt"].min().date()),
        "fecha_max": str(dataset["Date_dt"].max().date()),
        "clases": {"0": "Local", "1": "Empate", "2": "Visitante"},
        "modelos": list(modelos.keys()),
    }
    (MODEL_DIR / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nEntrenamiento terminado.")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
