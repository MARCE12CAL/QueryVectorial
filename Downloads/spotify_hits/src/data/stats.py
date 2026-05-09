# src/data/stats.py
"""
Cálculos estadísticos del dataset.
Principio SRP: solo produce métricas resumen, no carga ni modela.
"""

from __future__ import annotations

import pandas as pd


class DatasetStats:
    """Genera estadísticas descriptivas para el dashboard."""

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df

    @property
    def total_songs(self) -> int:
        return len(self._df)

    @property
    def hit_ratio(self) -> float:
        return self._df["hit"].mean()

    @property
    def mean_popularity(self) -> float:
        return self._df["popularity"].mean()

    @property
    def total_genres(self) -> int:
        return self._df["genre"].nunique() if "genre" in self._df.columns else 0

    def genre_hit_rates(self, top_n: int = 10) -> pd.DataFrame:
        """Tasa de hits por género, ordenada descendente."""
        return (
            self._df.groupby("genre")["hit"]
            .mean()
            .sort_values(ascending=False)
            .head(top_n)
            .reset_index()
            .rename(columns={"hit": "hit_rate"})
        )

    def audio_feature_comparison(self, features: list[str]) -> pd.DataFrame:
        """Medianas de atributos para hits vs no-hits."""
        return (
            self._df.groupby("hit")[features]
            .median()
            .T.rename(columns={0: "no_hit", 1: "hit"})
            .reset_index()
            .rename(columns={"index": "feature"})
        )

    def popularity_distribution(self, bins: int = 20) -> tuple[list, list]:
        """Histograma manual para Plotly."""
        counts, edges = pd.cut(
            self._df["popularity"], bins=bins, retbins=True
        ).value_counts(sort=False).align(
            pd.Series(range(bins)), fill_value=0
        )
        bin_centers = [(edges[i] + edges[i + 1]) / 2 for i in range(bins)]
        bin_counts = self._df["popularity"].value_counts(bins=bins, sort=False).values
        return bin_centers, bin_counts.tolist()
