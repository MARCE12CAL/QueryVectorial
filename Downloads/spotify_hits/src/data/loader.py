# src/data/loader.py
"""
Carga y preprocesamiento del dataset de Spotify.
Principio SRP: una clase, una responsabilidad — limpiar y estructurar datos.
Principio OCP: métodos de transformación extensibles sin modificar load().
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.config import AUDIO_FEATURES, DATASET_PATH, HIT_PERCENTILE, TARGET_COLUMN


class SpotifyDataLoader:
    """Carga, limpia y enriquece el dataset de Spotify."""

    def __init__(self, path: str = DATASET_PATH) -> None:
        self._path = path

    @st.cache_data(show_spinner=False)
    def load(_self) -> pd.DataFrame:  # noqa: N805 — self como _self por cache
        """Lee CSV, limpia y agrega columna 'hit'."""
        df = pd.read_csv(_self._path)
        df = _self._clean(df)
        df = _self._add_hit_column(df)
        return df

    # ── private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        df = df.drop_duplicates(subset=["track_id"])
        df = df.dropna(subset=AUDIO_FEATURES + ["popularity"])
        df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce")
        df = df.dropna(subset=["popularity"])
        return df.reset_index(drop=True)

    @staticmethod
    def _add_hit_column(df: pd.DataFrame) -> pd.DataFrame:
        threshold = np.percentile(df["popularity"], HIT_PERCENTILE)
        df[TARGET_COLUMN] = (df["popularity"] > threshold).astype(int)
        df.attrs["hit_threshold"] = float(threshold)
        return df
