from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from feature_engineering import construir_vector_consulta

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"

ARCHIVOS = {
    "Regresión Logística": "logistic_regression.joblib",
    "SVC (RBF)": "svc.joblib",
    "Random Forest": "random_forest.joblib",
    "KNN": "knn.joblib",
    "Árbol de Decisión": "decision_tree.joblib",
}
ETIQUETAS = ["Victoria local", "Empate", "Victoria visitante"]


def cargar_recursos():
    requeridos = [
        MODEL_DIR / "timeline.joblib",
        MODEL_DIR / "team_encoder.joblib",
        MODEL_DIR / "feature_columns.joblib",
    ] + [MODEL_DIR / f for f in ARCHIVOS.values()]
    faltan = [str(p.name) for p in requeridos if not p.exists()]
    if faltan:
        raise FileNotFoundError(
            "Aún no se han generado los modelos. Faltan: " + ", ".join(faltan)
            + ". Ejecuta: python train_models.py"
        )

    timeline = joblib.load(MODEL_DIR / "timeline.joblib")
    encoder = joblib.load(MODEL_DIR / "team_encoder.joblib")
    feature_columns = joblib.load(MODEL_DIR / "feature_columns.joblib")
    modelos = {name: joblib.load(MODEL_DIR / file) for name, file in ARCHIVOS.items()}
    return timeline, encoder, feature_columns, modelos


def predecir(local, visitante, fecha, hora="20:00"):
    timeline, encoder, feature_columns, modelos = cargar_recursos()
    if local == visitante:
        raise ValueError("Selecciona dos equipos diferentes.")

    X = construir_vector_consulta(
        timeline, local, visitante, fecha, hora,
        set(encoder.classes_), feature_columns
    )
    if X.isna().any().any():
        cols = X.columns[X.isna().any()].tolist()
        raise ValueError(
            "No hay historial suficiente para calcular todas las variables "
            f"de este partido. Variables sin datos: {cols[:8]}"
        )

    resultados = {}
    for nombre, modelo in modelos.items():
        proba = modelo.predict_proba(X)[0]
        clases = modelo.classes_
        ordenadas = np.zeros(3, dtype=float)
        for idx, clase in enumerate(clases):
            ordenadas[int(clase)] = proba[idx]
        resultados[nombre] = {
            "probabilidades": ordenadas,
            "prediccion": int(np.argmax(ordenadas)),
            "etiqueta": ETIQUETAS[int(np.argmax(ordenadas))],
        }
    return resultados
