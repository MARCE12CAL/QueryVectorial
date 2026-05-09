# src/visualization/charts.py
"""
Fábrica de gráficos Plotly con paleta morado oscuro.
Principio SRP: solo construye figuras, nunca las renderiza.
Principio OCP: agregar un gráfico nuevo = agregar un método, no modificar existentes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import AUDIO_FEATURES, THEME


_PURPLE_SCALE = [
    [0.0,  "#1A1328"],
    [0.3,  "#3D2580"],
    [0.6,  "#6B48B0"],
    [1.0,  "#A07FD4"],
]


def _base_layout(title: str = "") -> dict:
    return dict(
        title=dict(text=title, font=dict(color=THEME["text"], size=15)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=THEME["text_muted"], family="monospace"),
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=THEME["text"])),
    )


class ChartFactory:
    """Crea todas las figuras del dashboard."""

    # ── Distribución de popularidad ──────────────────────────────────────────
    @staticmethod
    def popularity_histogram(df: pd.DataFrame, threshold: float) -> go.Figure:
        fig = go.Figure()

        no_hit = df[df["hit"] == 0]["popularity"]
        hit    = df[df["hit"] == 1]["popularity"]

        bins = dict(start=0, end=100, size=3)
        fig.add_trace(go.Histogram(
            x=no_hit, xbins=bins, name="No Hit",
            marker_color=THEME["primary_dark"], opacity=0.8,
        ))
        fig.add_trace(go.Histogram(
            x=hit, xbins=bins, name="Hit",
            marker_color=THEME["accent"], opacity=0.8,
        ))
        fig.add_vline(
            x=threshold, line_width=2, line_dash="dash",
            line_color=THEME["success"],
            annotation_text=f"P75 = {threshold:.0f}",
            annotation_font_color=THEME["success"],
        )
        fig.update_layout(
            barmode="overlay",
            **_base_layout("Distribución de popularidad"),
            xaxis=dict(title="Popularidad", gridcolor="rgba(107,72,176,0.15)"),
            yaxis=dict(title="Canciones", gridcolor="rgba(107,72,176,0.15)"),
        )
        return fig

    # ── Tasa de hits por género ──────────────────────────────────────────────
    @staticmethod
    def genre_hit_rate(genre_df: pd.DataFrame) -> go.Figure:
        genre_df = genre_df.sort_values("hit_rate")
        colors = [
            THEME["success"] if r > 0.6
            else THEME["primary_light"] if r > 0.3
            else THEME["danger"]
            for r in genre_df["hit_rate"]
        ]
        fig = go.Figure(go.Bar(
            x=genre_df["hit_rate"] * 100,
            y=genre_df["genre"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in genre_df["hit_rate"] * 100],
            textposition="outside",
            textfont=dict(color=THEME["text"], size=11),
        ))
        fig.update_layout(
            **_base_layout("Tasa de hits por género"),
            xaxis=dict(title="% de hits", range=[0, 110], gridcolor="rgba(107,72,176,0.15)"),
            yaxis=dict(title=""),
            height=400,
        )
        return fig

    # ── Comparación atributos hits vs no-hits ────────────────────────────────
    @staticmethod
    def feature_comparison(comparison_df: pd.DataFrame) -> go.Figure:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name="No Hit",
            x=comparison_df["feature"],
            y=comparison_df["no_hit"],
            marker_color=THEME["primary_dark"],
        ))
        fig.add_trace(go.Bar(
            name="Hit",
            x=comparison_df["feature"],
            y=comparison_df["hit"],
            marker_color=THEME["accent"],
        ))
        fig.update_layout(
            barmode="group",
            **_base_layout("Medianas de atributos: Hit vs No Hit"),
            xaxis=dict(gridcolor="rgba(107,72,176,0.15)"),
            yaxis=dict(title="Mediana", gridcolor="rgba(107,72,176,0.15)"),
            height=380,
        )
        return fig

    # ── Importancia de features ──────────────────────────────────────────────
    @staticmethod
    def feature_importance(importances: pd.Series) -> go.Figure:
        imp = importances.sort_values()
        colors = [
            THEME["accent"] if v == imp.max()
            else THEME["primary_light"] if v > imp.median()
            else THEME["primary_dark"]
            for v in imp
        ]
        fig = go.Figure(go.Bar(
            x=imp.values * 100,
            y=imp.index,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in imp.values * 100],
            textposition="outside",
            textfont=dict(color=THEME["text"], size=11),
        ))
        fig.update_layout(
            **_base_layout("Importancia de atributos — Random Forest"),
            xaxis=dict(title="Importancia (%)", range=[0, 25], gridcolor="rgba(107,72,176,0.15)"),
            yaxis=dict(title=""),
            height=380,
        )
        return fig

    # ── ROC Curve simplificada ───────────────────────────────────────────────
    @staticmethod
    def metrics_comparison(metrics: dict) -> go.Figure:
        models  = ["Logistic Regression", "Random Forest"]
        metric_names = ["precision", "recall", "f1", "roc_auc"]
        labels = ["Precision", "Recall", "F1", "ROC-AUC"]
        colors = [THEME["primary_light"], THEME["accent"]]

        fig = go.Figure()
        for idx, model_key in enumerate(["logistic_regression", "random_forest"]):
            vals = [metrics[model_key][m] for m in metric_names]
            fig.add_trace(go.Bar(
                name=models[idx],
                x=labels,
                y=vals,
                marker_color=colors[idx],
                text=[f"{v:.3f}" for v in vals],
                textposition="outside",
                textfont=dict(color=THEME["text"], size=11),
            ))

        fig.update_layout(
            barmode="group",
            **_base_layout("Comparación de modelos — métricas"),
            yaxis=dict(range=[0, 1.1], gridcolor="rgba(107,72,176,0.15)"),
            height=380,
        )
        return fig

    # ── Scatter danceability vs energy ───────────────────────────────────────
    @staticmethod
    def scatter_features(df: pd.DataFrame, sample: int = 3000) -> go.Figure:
        sample_df = df.sample(min(sample, len(df)), random_state=42)
        fig = px.scatter(
            sample_df,
            x="danceability", y="energy",
            color="hit",
            color_discrete_map={0: THEME["primary_dark"], 1: THEME["accent"]},
            opacity=0.5,
            size_max=6,
            labels={"hit": "Hit"},
        )
        fig.update_layout(
            **_base_layout("Danceability vs Energy (muestra 3 000 canciones)"),
            xaxis=dict(gridcolor="rgba(107,72,176,0.15)"),
            yaxis=dict(gridcolor="rgba(107,72,176,0.15)"),
            height=380,
        )
        return fig
