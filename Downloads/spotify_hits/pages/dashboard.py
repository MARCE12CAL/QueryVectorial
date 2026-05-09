# pages/dashboard.py
"""
Dashboard principal — orquesta todas las secciones.
Principio SRP: solo renderiza secciones, la lógica vive en src/.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.auth import AuthService
from src.config import AUDIO_FEATURES, SLIDER_CONFIGS, THEME
from src.data import DatasetStats
from src.models import ModelTrainer
from src.visualization import ChartFactory


# ── CSS global del dashboard ─────────────────────────────────────────────────

def _dashboard_css() -> str:
    t = THEME
    return f"""
    <style>
    [data-testid="stAppViewContainer"] {{
        background: {t['bg_dark']};
    }}
    [data-testid="stHeader"] {{
        background: {t['bg_card']};
        border-bottom: 1px solid {t['primary']}44;
    }}
    [data-testid="stSidebar"] {{
        background: {t['bg_card']} !important;
        border-right: 1px solid {t['primary']}44;
    }}
    [data-testid="stSidebar"] * {{ color: {t['text']} !important; }}

    h1, h2, h3 {{ color: {t['text']} !important; }}
    p, li {{ color: {t['text_muted']}; }}

    /* Tabs */
    [data-testid="stTabs"] [role="tab"] {{
        color: {t['text_muted']} !important;
        border-radius: 6px 6px 0 0;
    }}
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {{
        color: {t['text']} !important;
        border-bottom: 2px solid {t['primary']} !important;
    }}

    /* Metric cards */
    [data-testid="stMetric"] {{
        background: {t['bg_card']};
        border: 1px solid {t['primary']}44;
        border-radius: 10px;
        padding: 1rem;
    }}
    [data-testid="stMetricValue"] {{ color: {t['accent']} !important; font-size: 1.8rem !important; }}
    [data-testid="stMetricLabel"] {{ color: {t['text_muted']} !important; }}

    /* Botones */
    [data-testid="stButton"] > button {{
        background: {t['primary']}22 !important;
        border: 1px solid {t['primary']}66 !important;
        color: {t['text']} !important;
        border-radius: 8px !important;
    }}
    [data-testid="stButton"] > button:hover {{
        background: {t['primary']}44 !important;
    }}

    /* Sliders */
    [data-testid="stSlider"] [role="slider"] {{
        background: {t['primary']} !important;
    }}
    [data-testid="stSlider"] > div > div {{
        background: {t['primary']}33 !important;
    }}

    /* Divider */
    hr {{ border-color: {t['primary']}33 !important; }}

    /* Callout personalizado */
    .hit-score-box {{
        background: {t['bg_card']};
        border: 2px solid {t['primary']};
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        margin-bottom: 1rem;
    }}
    .hit-score-num {{ font-size: 3.5rem; font-weight: 800; }}
    .story-card {{
        background: {t['bg_card']};
        border-left: 4px solid {t['primary']};
        border-radius: 0 8px 8px 0;
        padding: 1rem 1.25rem;
        margin-bottom: 1rem;
        color: {t['text_muted']};
        font-size: 0.9rem;
        line-height: 1.7;
    }}
    .story-card strong {{ color: {t['text']}; }}
    .badge {{
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 1px;
    }}
    </style>
    """


# ── Sidebar ──────────────────────────────────────────────────────────────────

def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown("## 🎵 Spotify Hits Lab")
        st.markdown(f"**Usuario:** {AuthService.get_display_name()}")
        st.markdown(f"**Rol:** {AuthService.get_current_user().role}")  # type: ignore[union-attr]
        st.divider()
        st.caption("Proyecto Final · ML Analytics")
        st.caption("Dataset: 232,725 canciones")
        st.caption("Target: popularidad > P75")
        st.divider()
        if st.button("Cerrar sesión", use_container_width=True):
            AuthService.logout()


# ── Tab 1: Panorama ──────────────────────────────────────────────────────────

def _tab_overview(df: pd.DataFrame, stats: DatasetStats) -> None:
    st.subheader("Métricas del dataset")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Canciones totales", f"{stats.total_songs:,}")
    c2.metric("Hits (>P75)", f"{stats.hit_ratio:.1%}")
    c3.metric("Popularidad media", f"{stats.mean_popularity:.1f}")
    c4.metric("Géneros", stats.total_genres)

    st.divider()

    col_a, col_b = st.columns(2)
    with col_a:
        threshold = df.attrs.get("hit_threshold", 55.0)
        fig = ChartFactory.popularity_histogram(df, threshold)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        genre_df = stats.genre_hit_rates(top_n=10)
        fig2 = ChartFactory.genre_hit_rate(genre_df)
        st.plotly_chart(fig2, use_container_width=True)

    comparison_df = stats.audio_feature_comparison(AUDIO_FEATURES)
    st.plotly_chart(
        ChartFactory.feature_comparison(comparison_df),
        use_container_width=True,
    )

    fig_scatter = ChartFactory.scatter_features(df)
    st.plotly_chart(fig_scatter, use_container_width=True)


# ── Tab 2: Modelo ────────────────────────────────────────────────────────────

def _tab_model(training_results: dict) -> None:
    metrics = training_results["metrics"]
    importances = training_results["feature_importances"]

    st.subheader("Comparación de modelos")
    st.info(
        "**¿Por qué no usar Accuracy?** "
        "Con 76.9% de 'no hits', un clasificador trivial que prediga siempre 'no hit' "
        "alcanza 76.9% de accuracy — sin aprender nada. "
        "Por eso usamos **F1, Recall y ROC-AUC**.",
        icon="⚠️",
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Logistic Regression (baseline)**")
        m = metrics["logistic_regression"]
        st.metric("ROC-AUC", m["roc_auc"])
        st.metric("F1-Score", m["f1"])
        st.metric("Precision", m["precision"])
        st.metric("Recall", m["recall"])

    with col2:
        st.markdown("**Random Forest ✓ (principal)**")
        m = metrics["random_forest"]
        st.metric("ROC-AUC", m["roc_auc"])
        st.metric("F1-Score", m["f1"])
        st.metric("Precision", m["precision"])
        st.metric("Recall", m["recall"])

    st.divider()

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(
            ChartFactory.metrics_comparison(metrics),
            use_container_width=True,
        )
    with col_b:
        st.plotly_chart(
            ChartFactory.feature_importance(importances),
            use_container_width=True,
        )

    st.subheader("Importancia de atributos")
    for feat, val in importances.items():
        st.progress(float(val), text=f"**{feat}** — {val:.1%}")


# ── Tab 3: Laboratorio ───────────────────────────────────────────────────────

def _tab_lab(training_results: dict) -> None:
    clf = training_results["classifier"]
    t = THEME

    st.subheader("Laboratorio de Hits — Predictor en tiempo real")
    st.caption("Mueve los sliders y observa cómo cambia la probabilidad de éxito.")

    col_sliders, col_result = st.columns([2, 1])

    with col_sliders:
        values: dict[str, float] = {}
        for feature, cfg in SLIDER_CONFIGS.items():
            values[feature] = st.slider(
                cfg.label,
                min_value=float(cfg.min_val),
                max_value=float(cfg.max_val),
                value=float(cfg.default),
                step=float(cfg.step),
                key=f"lab_{feature}",
            )

        col_r, col_h = st.columns(2)
        with col_r:
            if st.button("🔄 Reset", use_container_width=True):
                for feature, cfg in SLIDER_CONFIGS.items():
                    st.session_state[f"lab_{feature}"] = float(cfg.default)
                st.rerun()
        with col_h:
            if st.button("⭐ Preset hit", use_container_width=True):
                for feature, cfg in SLIDER_CONFIGS.items():
                    st.session_state[f"lab_{feature}"] = float(cfg.hit_preset)
                st.rerun()

    with col_result:
        # Construir vector de predicción con todas las features
        full_features = {f: 0.5 for f in AUDIO_FEATURES}
        full_features.update(values)
        X_input = pd.DataFrame([full_features])[AUDIO_FEATURES]

        prob = float(clf.predict_proba(X_input)[0])
        pct = int(prob * 100)

        color = (
            t["success"]  if prob >= 0.65
            else t["warning"] if prob >= 0.40
            else t["danger"]
        )
        verdict = (
            "🎯 Alta probabilidad de hit"   if prob >= 0.65
            else "⚡ Canción promedio"        if prob >= 0.40
            else "🔻 Baja probabilidad"
        )

        st.markdown(
            f'<div class="hit-score-box">'
            f'<p style="color:{t["text_muted"]};margin:0;font-size:0.8rem;letter-spacing:2px;">PROBABILIDAD DE HIT</p>'
            f'<div class="hit-score-num" style="color:{color};">{pct}%</div>'
            f'<p style="color:{color};font-size:0.9rem;margin:0;">{verdict}</p>'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.progress(prob)

        st.markdown("**Tus atributos:**")
        for feat, val in values.items():
            display_val = f"{val:.0f}" if feat == "tempo" else f"{val:.2f}"
            st.caption(f"`{feat}` → **{display_val}**")


# ── Tab 4: Historia ──────────────────────────────────────────────────────────

def _tab_story() -> None:
    stories = [
        (
            "01 · El problema del umbral",
            "Si definimos 'hit' como popularidad > 75, solo el 3–5% califican. "
            "Un clasificador que siempre diga 'no hit' tendría 95% de accuracy — completamente inútil. "
            "La solución estadística: <strong>percentil 75 de la distribución real (score = 55)</strong>, "
            "logrando un balance 23%/77% manejable sin técnicas extremas.",
        ),
        (
            "02 · El género importa (mucho)",
            "El <strong>Pop</strong> tiene tasa de hits del 97.8% — casi toda canción pop es exitosa. "
            "Rap y Rock siguen con ~70%. Classical y World tienen menos del 10%. "
            "El género es el predictor más poderoso que un sello discográfico debe considerar primero.",
        ),
        (
            "03 · La fórmula acústica",
            "Los hits son <strong>menos acústicos, más energéticos, más bailables y más fuertes</strong>. "
            "El hallazgo más sorprendente: <em>acousticness</em> es el predictor más importante. "
            "Las canciones producidas electrónicamente dominan las listas de Spotify.",
        ),
        (
            "04 · Límites del modelo",
            "Marketing, viralidad en redes, sincronizaciones en series/películas o el fenómeno cultural "
            "no están en el dataset. Un artista desconocido con atributos perfectos puede quedarse en el anonimato. "
            "El modelo captura <strong>patrones musicales objetivos</strong>, no el éxito comercial completo.",
        ),
        (
            "05 · Valor para la industria",
            "Un sello discográfico puede usar este sistema para <strong>filtrar demos</strong> antes de "
            "costosas producciones, <strong>guiar arreglos musicales</strong> (¿subir el tempo? ¿reducir acústica?) "
            "y <strong>comparar candidatos</strong> de manera objetiva. No reemplaza la escucha humana.",
        ),
    ]

    for title, text in stories:
        st.markdown(
            f'<div class="story-card"><strong>{title}</strong><br>{text}</div>',
            unsafe_allow_html=True,
        )


# ── Entry point ──────────────────────────────────────────────────────────────

def render_dashboard(df: pd.DataFrame, training_results: dict) -> None:
    st.markdown(_dashboard_css(), unsafe_allow_html=True)
    _render_sidebar()

    st.title("🎵 Laboratorio de Hits de Spotify")
    st.caption(f"Dataset: {len(df):,} canciones · Umbral estadístico: P75 = {df.attrs.get('hit_threshold', 55):.0f}")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Panorama", "🤖 Modelo", "🧪 Laboratorio", "📖 La historia"]
    )

    stats = DatasetStats(df)

    with tab1:
        _tab_overview(df, stats)
    with tab2:
        _tab_model(training_results)
    with tab3:
        _tab_lab(training_results)
    with tab4:
        _tab_story()
