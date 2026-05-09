# 🎵 Spotify Hits Lab

Proyecto final de Machine Learning — Predicción de hits musicales con análisis interactivo.

## Estructura del proyecto

```
spotify_hits/
├── app.py                        # Entrypoint principal
├── requirements.txt
├── SpotifyFeatures.csv           # Dataset (232,725 canciones)
│
├── src/
│   ├── config/
│   │   └── settings.py           # Constantes, tema, configuración (SRP)
│   │
│   ├── auth/
│   │   ├── user_store.py         # Almacén de usuarios con bcrypt (SRP)
│   │   └── auth_service.py       # Estado de sesión Streamlit (SRP)
│   │
│   ├── data/
│   │   ├── loader.py             # Carga y limpieza del CSV (SRP)
│   │   └── stats.py              # Estadísticas descriptivas (SRP)
│   │
│   ├── models/
│   │   ├── base.py               # Interfaz abstracta HitClassifier (ISP + DIP)
│   │   └── random_forest.py      # Random Forest + Logistic Regression (OCP)
│   │
│   └── visualization/
│       └── charts.py             # Fábrica de gráficos Plotly (OCP + SRP)
│
└── pages/
    ├── login_page.py             # Pantalla de login (SRP)
    └── dashboard.py              # Dashboard principal (SRP)
```

## Principios SOLID aplicados

| Principio | Donde se aplica |
|-----------|----------------|
| **S** — Single Responsibility | Cada módulo tiene una sola razón de cambio |
| **O** — Open/Closed | `HitClassifier` base permite agregar XGBoost sin tocar el dashboard |
| **L** — Liskov Substitution | Cualquier `HitClassifier` puede reemplazar al RF sin romper nada |
| **I** — Interface Segregation | `HitClassifier` expone solo lo que el dashboard necesita |
| **D** — Dependency Inversion | El dashboard depende de la abstracción, no de sklearn directamente |

## Instalación y ejecución

```bash
# 1. Clonar / descomprimir el proyecto
cd spotify_hits

# 2. Crear entorno virtual (recomendado)
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Colocar el dataset en la raíz del proyecto
# El archivo debe llamarse: SpotifyFeatures.csv

# 5. Ejecutar la app
streamlit run app.py
```

## Accesos demo

| Usuario   | Contraseña | Rol     |
|-----------|------------|---------|
| admin     | admin123   | Admin   |
| demo      | demo2024   | Viewer  |
| profesor  | spotify    | Viewer  |

## Decisiones técnicas clave

### ¿Por qué P75 como umbral?
Un umbral arbitrario (popularidad > 75) genera solo 3–5% de hits → desbalance severo.
El percentil 75 de la distribución real produce ~23% hits, balance manejable con `class_weight='balanced'`.

### ¿Por qué no usar Accuracy?
Con 76.9% de "no hits", un clasificador trivial alcanza 76.9% de accuracy sin aprender nada.
Las métricas correctas son **F1-Score**, **Recall** y **ROC-AUC**.

### ¿Por qué Random Forest sobre Logistic Regression?
- Captura relaciones no lineales entre atributos
- Produce importancias de variables interpretables
- ROC-AUC superior en este dataset (~0.87 vs ~0.81)

## Dataset
- **Fuente:** [Ultimate Spotify Tracks DB — Kaggle](https://www.kaggle.com/datasets/zaheenhamidani/ultimate-spotify-tracks-db)
- **Registros:** 232,725 canciones
- **Features:** danceability, energy, valence, acousticness, tempo, loudness, instrumentalness, speechiness, liveness
- **Target:** `hit` = 1 si `popularity > percentile(75)` = 1 si `popularity > 55`
