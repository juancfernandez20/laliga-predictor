# LaLiga Predictor

Aplicación Streamlit para estimar el resultado de un partido de LaLiga mediante cinco clasificadores:
Regresión Logística, SVC (RBF), Random Forest, KNN y Árbol de Decisión.

## 1. Estado del repositorio

El código de la interfaz y la lógica de entrenamiento están preparados. Se incluyen tres CSV de Primera División que estaban disponibles en tu biblioteca (`LaLiga23_24.csv`, `LaLiga24_25.csv` y `LaLiga25_26.csv`). **Faltan seis CSV y los modelos aún no están entrenados**, por lo que todavía no se pueden mostrar probabilidades reales.

El proyecto replica la ingeniería de variables del notebook `PrediccionDePartidos_CRISP_DM (2).ipynb`:
- Ventana histórica de cinco partidos (T−1…T−5).
- Ocho estadísticas: GF, GA, tiros, tiros a puerta, faltas, córneres, amarillas y rojas.
- Promedios de los últimos cinco partidos.
- Promedios específicos como local y como visitante.
- Promedio de puntos recientes.
- `Time_Bin`: 0 antes de las 19:00 y 1 desde las 19:00.
- Códigos de equipo y objetivo H=0, D=1, A=2.

## 2. Archivos CSV necesarios

Completa la carpeta `data/raw/` con los seis CSV faltantes:

### Primera División
- `LaLiga22_23.csv`
- `LaLiga22_23.csv`
- `LaLiga26_27.csv`
- `LaLiga26_27.csv`

### Segunda División
- `LaLiga2_22_23.csv`
- `LaLiga2_23_24.csv`
- `LaLiga2_24_25.csv`
- `LaLiga2_25_26.csv`

Los tres archivos SP1 ya incluidos se conservan en `data/raw/`. Los CSV restantes deben contener, como mínimo, las columnas de Football-Data:
`Date, Time, HomeTeam, AwayTeam, FTHG, FTAG, FTR, HS, AS, HST, AST, HF, AF, HC, AC, HY, AY, HR, AR`.

La temporada 22/23 de Primera y los archivos de Segunda alimentan el historial; el entrenamiento de Primera comienza el 01/08/2023, igual que en el notebook.

## 3. Instalación local (Windows)

Abre una terminal en la carpeta del repositorio:

```bash
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Coloca los CSV en `data/raw/` y ejecuta:

```bash
python train_models.py
```

El entrenamiento genera los archivos `.joblib` en `models/`. Después inicia Streamlit:

```bash
streamlit run app.py
```

## 4. Publicar en GitHub y Streamlit Community Cloud

1. Crea un repositorio GitHub llamado `laliga-predictor`.
2. Sube los archivos de este proyecto y los CSV requeridos (si el repositorio será público, verifica que tienes derecho a publicar los datos).
3. Ejecuta el entrenamiento y conserva los archivos `models/*.joblib` fuera de Git por defecto. Para un despliegue simple puedes quitar temporalmente esa regla del `.gitignore` y subir los modelos, siempre que el tamaño del repositorio sea razonable. Si son grandes, usa Git LFS o almacenamiento externo.
4. En Streamlit Community Cloud selecciona el repositorio, rama `main` y archivo principal `app.py`.

La app se actualiza cuando se hacen cambios en el repositorio. No subas contraseñas, tokens ni archivos `secrets.toml` a GitHub.

## 5. Regla temporal de predicción

La aplicación usa solo partidos cuya fecha sea **estrictamente anterior** a la fecha elegida. Si consultas un partido histórico, tampoco utiliza el resultado de ese partido ni el de ningún otro partido del mismo día. Es una decisión conservadora porque la interfaz permite elegir fecha, pero no conoce el orden exacto de todos los encuentros de esa jornada.

## 6. Consideraciones técnicas importantes

- El `LabelEncoder` se ajusta con los equipos presentes en el conjunto de entrenamiento y se guarda para reutilizar exactamente sus códigos.
- Se conservan las 117 variables predictoras del notebook. El entrenamiento se detiene si el número de variables no coincide o si hay valores faltantes; no se imputan silenciosamente.
- Los cinco pipelines aplican `StandardScaler`; KNN aplica además `SelectKBest(f_classif, k=60)`.
- Las probabilidades se reordenan explícitamente como Local, Empate y Visitante.
- La predicción no es una garantía de resultado ni una recomendación de apuestas.

## 7. Próximo paso

Antes de entrenar, se deben incorporar los nueve CSV y comprobar que sus nombres de equipos y columnas coinciden con el notebook. Si cambian las temporadas o se agregan equipos nuevos, habrá que reentrenar y guardar nuevamente los modelos.
