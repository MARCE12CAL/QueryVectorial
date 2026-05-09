# src/config/settings.py
"""
Configuración central de la aplicación.
Principio SRP: cada constante tiene una sola razón de existir aquí.
"""

from dataclasses import dataclass, field
from typing import Final

# ── Dataset ──────────────────────────────────────────────────────────────────
DATASET_PATH: Final[str] = "SpotifyFeatures.csv"
HIT_PERCENTILE: Final[int] = 75          # criterio estadístico del target
RANDOM_STATE: Final[int] = 42

# ── Features ─────────────────────────────────────────────────────────────────
AUDIO_FEATURES: Final[list[str]] = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "tempo",
    "loudness",
    "instrumentalness",
    "speechiness",
    "liveness",
]

TARGET_COLUMN: Final[str] = "hit"

# ── Modelo ───────────────────────────────────────────────────────────────────
N_ESTIMATORS: Final[int] = 200
MAX_DEPTH: Final[int] = 15
CLASS_WEIGHT: Final[str] = "balanced"

# ── Slider ranges para el laboratorio ────────────────────────────────────────
@dataclass(frozen=True)
class SliderConfig:
    label: str
    min_val: float
    max_val: float
    step: float
    default: float
    hit_preset: float


SLIDER_CONFIGS: Final[dict[str, SliderConfig]] = {
    "danceability":    SliderConfig("Danceability",    0.0,   1.0,  0.01, 0.55, 0.63),
    "energy":          SliderConfig("Energy",          0.0,   1.0,  0.01, 0.58, 0.66),
    "valence":         SliderConfig("Valence",         0.0,   1.0,  0.01, 0.44, 0.47),
    "acousticness":    SliderConfig("Acousticness",    0.0,   1.0,  0.01, 0.30, 0.12),
    "tempo":           SliderConfig("Tempo (BPM)",    60.0, 210.0,  1.0, 115.0, 120.0),
    "loudness":        SliderConfig("Loudness (dB)",  -30.0,  0.0,  0.5,  -8.4, -6.4),
}

# ── Paleta morado oscuro ──────────────────────────────────────────────────────
THEME = {
    "primary":       "#6B48B0",   # morado principal
    "primary_light": "#8B6CC8",   # morado suave
    "primary_dark":  "#3D2580",   # morado muy oscuro
    "accent":        "#A07FD4",   # lavanda suave
    "bg_dark":       "#1A1328",   # fondo oscuro
    "bg_card":       "#231B3A",   # tarjeta
    "bg_input":      "#2D2248",   # inputs
    "text":          "#EDE9F8",   # texto principal
    "text_muted":    "#9B8EC4",   # texto secundario
    "success":       "#5BB88A",   # verde éxito
    "warning":       "#C9913A",   # ámbar
    "danger":        "#C05070",   # rojo suave
}
