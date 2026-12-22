from datetime import date, time
from pathlib import Path
import json

import streamlit as st
import pandas as pd

from prediction import predecir, cargar_recursos, ARCHIVOS, ETIQUETAS

METRICS_PATH = Path(__file__).resolve().parent / "models" / "metrics.json"

st.subheader("Métricas de evaluación por modelo")

if METRICS_PATH.exists():
    raw_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    df_metrics = (
        pd.DataFrame.from_dict(raw_metrics, orient="index")
        .rename(
            columns={
                "accuracy": "Accuracy",
                "f1_weighted": "F1 (weighted)",
                "f1_macro": "F1 (macro)",
                "log_loss": "Log-Loss",
            }
        )
    )

    st.dataframe(
        df_metrics.style.format({
            "Accuracy": "{:.4f}",
            "F1 (weighted)": "{:.4f}",
            "F1 (macro)": "{:.4f}",
            "Log-Loss": "{:.4f}",
        }),
        use_container_width=True,
    )

    modelo_sel = st.selectbox("Detalle del modelo", list(raw_metrics.keys()))
    m = raw_metrics[modelo_sel]
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{m['accuracy']:.2%}")
    c2.metric("F1 (weighted)", f"{m['f1_weighted']:.4f}")
    c3.metric("Log-Loss", f"{m['log_loss']:.4f}")
else:
    st.info("Aún no existe `models/metrics.json`. Ejecuta `train_models.py` y sube el archivo a GitHub.")

st.set_page_config(
    page_title="LaLiga Predictor",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.main {background: #0b1220;}
.block-container {padding-top: 2rem; max-width: 1200px;}
.match-header {
    background: linear-gradient(120deg, #172554, #312e81);
    padding: 1.5rem; border-radius: 16px; color: white;
    text-align: center; margin-bottom: 1rem;
}
.model-card {
    background: #111c30; border: 1px solid #263650;
    border-radius: 14px; padding: 1rem 1.1rem; margin-bottom: .8rem;
}
.small-muted {color: #9ca3af; font-size: .88rem;}
.prob-label {font-size: .86rem; color: #cbd5e1;}
</style>
""", unsafe_allow_html=True)

st.title("⚽ LaLiga Predictor")
st.caption("Predicción de resultados mediante cinco modelos de clasificación")

model_dir = Path(__file__).resolve().parent / "models"
metadata_path = model_dir / "metadata.json"
modelos_listos = metadata_path.exists() and all(
    (model_dir / f).exists() for f in ARCHIVOS.values()
)

if not modelos_listos:
    st.warning(
        "La interfaz está preparada, pero todavía no hay modelos entrenados. "
        "Añade los CSV indicados en README.md y ejecuta `python train_models.py`."
    )

try:
    timeline, encoder, _, _ = cargar_recursos()
    equipos = sorted(encoder.classes_.tolist())
    fecha_min = pd.Timestamp(timeline["Date_dt"].min()).date()
    fecha_max = date.today()
    fecha_default = max(fecha_min, min(date.today(), fecha_max))
except Exception:
    equipos = ["Atlético de Madrid", "Sevilla"]
    fecha_min = date(2023, 8, 1)
    fecha_default = date.today()

with st.sidebar:
    st.header("Configuración del partido")
    st.caption("Selecciona equipos y fecha de consulta.")
    local_default = "Ath Madrid" if "Ath Madrid" in equipos else (
        "Atletico Madrid" if "Atletico Madrid" in equipos else equipos[0]
    )
    visitante_default = "Sevilla" if "Sevilla" in equipos else equipos[min(1, len(equipos)-1)]
    local = st.selectbox(
        "Equipo local", equipos,
        index=equipos.index(local_default) if local_default in equipos else 0
    )
    visitantes = [e for e in equipos if e != local]
    visitante = st.selectbox(
        "Equipo visitante", visitantes,
        index=visitantes.index(visitante_default) if visitante_default in visitantes else 0
    )
    fecha = st.date_input(
        "Fecha del partido", value=fecha_default,
        min_value=fecha_min, max_value=date(2035, 12, 31),
        format="DD/MM/YYYY"
    )
    hora = st.time_input("Hora aproximada", value=time(20, 0))
    ejecutar = st.button("Generar predicción", type="primary", use_container_width=True)

st.markdown(
    f'<div class="match-header"><div class="small-muted">PARTIDO SELECCIONADO</div>'
    f'<h2>{local}　vs　{visitante}</h2><div>{fecha.strftime("%d/%m/%Y")}'
    f' · {hora.strftime("%H:%M")}</div></div>',
    unsafe_allow_html=True
)

if ejecutar:
    if not modelos_listos:
        st.error("Primero debes entrenar los modelos con los CSV históricos.")
    else:
        try:
            with st.spinner("Calculando variables históricas y ejecutando modelos..."):
                resultados = predecir(local, visitante, fecha, hora.strftime("%H:%M"))
            st.subheader("Resultados de los cinco modelos")
            orden = list(resultados.items())
            for fila in range(0, len(orden), 2):
                cols = st.columns(2)
                for col, (nombre, dato) in zip(cols, orden[fila:fila+2]):
                    p = dato["probabilidades"]
                    with col:
                        st.markdown(f'<div class="model-card"><h3>{nombre}</h3>', unsafe_allow_html=True)
                        st.metric("Resultado más probable", dato["etiqueta"])
                        for etiqueta, valor in zip(ETIQUETAS, p):
                            st.write(f"**{etiqueta}: {valor*100:.1f}%**")
                            st.progress(float(valor))
                        st.markdown("</div>", unsafe_allow_html=True)
            st.info(
                "Las probabilidades se calculan con el historial disponible antes "
                "de la fecha seleccionada. Se excluyen todos los partidos de esa "
                "misma fecha para evitar usar resultados posteriores."
            )
        except Exception as exc:
            st.error(f"No fue posible generar la predicción: {exc}")
else:
    st.subheader("Modelos disponibles")
    st.write(
        "La aplicación comparará las predicciones de Regresión Logística, SVC (RBF), "
        "Random Forest, KNN y Árbol de Decisión."
    )
    st.info(
        "Ejemplo de diseño: Atlético de Madrid como local frente a Sevilla como visitante. "
        "Los resultados solo aparecerán cuando se carguen los datos y se entrenen los modelos."
    )

with st.expander("Criterio temporal y prevención de fuga de información"):
    st.markdown("""
    - Para una fecha consultada se consideran únicamente partidos con fecha **anterior**.
    - Se excluyen todos los encuentros disputados el mismo día de la consulta.
    - Las características históricas replican la ventana T−1…T−5, los promedios generales,
      los promedios por condición y los puntos recientes del notebook.
    - La fecha elegida no incorpora goles, tiros, tarjetas ni resultado del propio encuentro.
    """)
