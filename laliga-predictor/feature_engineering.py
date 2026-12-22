from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd

N_VENTANA = 5
ESTADISTICAS_CLAVE = {
    "GF": ("FTHG", "FTAG"),
    "GA": ("FTAG", "FTHG"),
    "Shots": ("HS", "AS"),
    "SOT": ("HST", "AST"),
    "Fouls": ("HF", "AF"),
    "Corners": ("HC", "AC"),
    "Yellow": ("HY", "AY"),
    "Red": ("HR", "AR"),
}

MAPA_NOMBRES_SP2 = {
    "Espanol": "Espanol",
    "Alaves": "Alaves",
    "Real Oviedo": "Oviedo",
    "Sporting Gijon": "Sp Gijon",
}
MAPA_TARGET = {"H": 0, "D": 1, "A": 2}
FEATURE_METADATA = ["Date_dt", "HomeTeam", "AwayTeam", "FTR"]


def preparar_csv(df: pd.DataFrame, division: str) -> pd.DataFrame:
    """Normaliza las columnas mínimas de un CSV de Football-Data."""
    requeridas = [
        "Date", "Time", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
        "HS", "AS", "HST", "AST", "HF", "AF", "HC", "AC", "HY", "AY",
        "HR", "AR",
    ]
    faltantes = [c for c in requeridas if c not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas en el CSV {division}: {faltantes}")

    out = df[requeridas].copy()
    out["Division"] = division
    out["Date_dt"] = pd.to_datetime(out["Date"], dayfirst=True, errors="coerce")
    out["Time"] = out["Time"].astype(str).str.strip()
    hora = pd.to_numeric(out["Time"].str.split(":").str[0], errors="coerce")
    out["Time_Bin"] = np.where(hora >= 19, 1, 0)
    if division == "SP2":
        out["HomeTeam"] = out["HomeTeam"].replace(MAPA_NOMBRES_SP2)
        out["AwayTeam"] = out["AwayTeam"].replace(MAPA_NOMBRES_SP2)

    for col in requeridas[4:]:
        if col not in ("FTR",):
            out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=["Date_dt", "HomeTeam", "AwayTeam", "FTR"])
    out = out[out["FTR"].isin(MAPA_TARGET)]
    return out


def cargar_historial(data_dir: str = "data/raw") -> pd.DataFrame:
    """Carga 5 temporadas SP1 y 4 temporadas SP2 indicadas en README."""
    data_dir = Path(data_dir)
    sp1 = ["LaLiga22_23.csv", "LaLiga23_24.csv", "LaLiga24_25.csv",
           "LaLiga25_26.csv", "LaLiga26_27.csv"]
    sp2 = ["LaLiga2_22_23.csv", "LaLiga2_23_24.csv",
           "LaLiga2_24_25.csv", "LaLiga2_25_26.csv"]

    frames = []
    for name in sp1:
        path = data_dir / name
        if not path.exists():
            raise FileNotFoundError(f"No se encontró {path}")
        frames.append(preparar_csv(pd.read_csv(path), "SP1"))

    for name in sp2:
        path = data_dir / name
        if not path.exists():
            raise FileNotFoundError(f"No se encontró {path}")
        frames.append(preparar_csv(pd.read_csv(path), "SP2"))

    timeline = pd.concat(frames, ignore_index=True)
    # Orden estable para reproducibilidad. La consulta por fecha excluirá toda la fecha elegida.
    timeline = timeline.sort_values(["Date_dt", "Time"], kind="mergesort").reset_index(drop=True)
    return timeline


def _registro_equipo(row: pd.Series, es_local: bool) -> dict:
    if es_local:
        registro = {stat: row[col_local] for stat, (col_local, _) in ESTADISTICAS_CLAVE.items()}
        puntos = 3 if row["FTR"] == "H" else (1 if row["FTR"] == "D" else 0)
    else:
        registro = {stat: row[col_vis] for stat, (_, col_vis) in ESTADISTICAS_CLAVE.items()}
        puntos = 3 if row["FTR"] == "A" else (1 if row["FTR"] == "D" else 0)
    registro["Pts"] = puntos
    return registro


def construir_features_partido(local: str, visitante: str, fecha, hora: str,
                               hist_gen: dict, hist_loc: dict, hist_vis: dict,
                               n_ventana: int = N_VENTANA) -> dict:
    """Replica la estructura T1..T5, Prom5, condición y puntos del notebook."""
    fecha = pd.Timestamp(fecha)
    hora_num = pd.to_numeric(str(hora).strip().split(":")[0], errors="coerce")
    feat = {"Date_dt": fecha, "Time_Bin": int(pd.notna(hora_num) and hora_num >= 19),
            "HomeTeam": local, "AwayTeam": visitante, "FTR": None}

    h_gen_l = hist_gen.get(local, [])
    h_gen_v = hist_gen.get(visitante, [])
    h_loc_l = hist_loc.get(local, [])
    h_vis_v = hist_vis.get(visitante, [])

    for stat in ESTADISTICAS_CLAVE:
        for t in range(1, n_ventana + 1):
            feat[f"Home_{stat}_T{t}"] = h_gen_l[-t][stat] if len(h_gen_l) >= t else np.nan
            feat[f"Away_{stat}_T{t}"] = h_gen_v[-t][stat] if len(h_gen_v) >= t else np.nan

        feat[f"Home_{stat}_Prom{n_ventana}"] = (
            np.mean([p[stat] for p in h_gen_l[-n_ventana:]])
            if len(h_gen_l) >= n_ventana else np.nan
        )
        feat[f"Away_{stat}_Prom{n_ventana}"] = (
            np.mean([p[stat] for p in h_gen_v[-n_ventana:]])
            if len(h_gen_v) >= n_ventana else np.nan
        )
        feat[f"Home_{stat}_Local_Prom{n_ventana}"] = (
            np.mean([p[stat] for p in h_loc_l[-n_ventana:]]) if h_loc_l else np.nan
        )
        feat[f"Away_{stat}_Visita_Prom{n_ventana}"] = (
            np.mean([p[stat] for p in h_vis_v[-n_ventana:]]) if h_vis_v else np.nan
        )

    feat[f"Home_Puntos_Prom{n_ventana}"] = (
        np.mean([p["Pts"] for p in h_gen_l[-n_ventana:]])
        if len(h_gen_l) >= n_ventana else np.nan
    )
    feat[f"Away_Puntos_Prom{n_ventana}"] = (
        np.mean([p["Pts"] for p in h_gen_v[-n_ventana:]])
        if len(h_gen_v) >= n_ventana else np.nan
    )
    return feat


def generar_dataset_modelado(timeline: pd.DataFrame,
                             fecha_corte: str = "2023-08-01") -> pd.DataFrame:
    """
    Recorre SP1 y SP2 en orden cronológico.
    Solo crea filas de entrenamiento para SP1 desde fecha_corte.
    Actualiza el historial después de construir cada fila (sin fuga de datos).
    """
    hist_gen, hist_loc, hist_vis = {}, {}, {}
    filas = []

    for _, row in timeline.iterrows():
        local, visitante = row["HomeTeam"], row["AwayTeam"]

        if row["Division"] == "SP1" and row["Date_dt"] >= pd.Timestamp(fecha_corte):
            feat = construir_features_partido(
                local, visitante, row["Date_dt"], row["Time"],
                hist_gen, hist_loc, hist_vis
            )
            feat["FTR"] = row["FTR"]
            filas.append(feat)

        reg_l = _registro_equipo(row, True)
        reg_v = _registro_equipo(row, False)
        hist_gen.setdefault(local, []).append(reg_l)
        hist_loc.setdefault(local, []).append(reg_l)
        hist_gen.setdefault(visitante, []).append(reg_v)
        hist_vis.setdefault(visitante, []).append(reg_v)

    return pd.DataFrame(filas)


def construir_vector_consulta(timeline: pd.DataFrame, local: str, visitante: str,
                              fecha, hora: str, equipos_conocidos: set[str],
                              feature_columns: list[str]) -> pd.DataFrame:
    """
    Construye el vector usando exclusivamente partidos cuya fecha sea ANTERIOR
    a la fecha consultada. Excluye todos los partidos del mismo día para evitar
    ambigüedad cuando solo se selecciona una fecha, no una hora de inicio.
    """
    fecha = pd.Timestamp(fecha)
    previos = timeline[timeline["Date_dt"] < fecha].copy()
    if local not in equipos_conocidos or visitante not in equipos_conocidos:
        desconocidos = [x for x in (local, visitante) if x not in equipos_conocidos]
        raise ValueError(f"Equipo(s) no presentes en el entrenamiento: {desconocidos}")

    hist_gen, hist_loc, hist_vis = {}, {}, {}
    for _, row in previos.sort_values(["Date_dt", "Time"], kind="mergesort").iterrows():
        h, a = row["HomeTeam"], row["AwayTeam"]
        reg_l = _registro_equipo(row, True)
        reg_v = _registro_equipo(row, False)
        hist_gen.setdefault(h, []).append(reg_l)
        hist_loc.setdefault(h, []).append(reg_l)
        hist_gen.setdefault(a, []).append(reg_v)
        hist_vis.setdefault(a, []).append(reg_v)

    feat = construir_features_partido(
        local, visitante, fecha, hora, hist_gen, hist_loc, hist_vis
    )
    feat["HomeTeam_Code"] = int(sorted(equipos_conocidos).index(local))
    feat["AwayTeam_Code"] = int(sorted(equipos_conocidos).index(visitante))
    X = pd.DataFrame([feat])
    for col in feature_columns:
        if col not in X:
            X[col] = np.nan
    return X[feature_columns]
