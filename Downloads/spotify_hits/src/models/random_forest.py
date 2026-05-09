# src/models/random_forest.py
"""
Implementación concreta con Random Forest.
Principio OCP: si se quiere probar XGBoost, se crea XGBoostClassifier(HitClassifier)
sin modificar este archivo ni el dashboard.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    AUDIO_FEATURES,
    CLASS_WEIGHT,
    MAX_DEPTH,
    N_ESTIMATORS,
    RANDOM_STATE,
    TARGET_COLUMN,
)
from .base import HitClassifier


class RandomForestHitClassifier(HitClassifier):
    """Clasificador de hits basado en Random Forest balanceado."""

    def __init__(self) -> None:
        self._model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=MAX_DEPTH,
            class_weight=CLASS_WEIGHT,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        self._trained = False
        self._feature_names: list[str] = []

    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        self._feature_names = list(X.columns)
        self._model.fit(X, y)
        self._trained = True

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._assert_trained()
        return self._model.predict_proba(X)[:, 1]

    def feature_importances(self) -> pd.Series:
        self._assert_trained()
        return pd.Series(
            self._model.feature_importances_,
            index=self._feature_names,
        ).sort_values(ascending=False)

    def is_trained(self) -> bool:
        return self._trained

    def _assert_trained(self) -> None:
        if not self._trained:
            raise RuntimeError("El modelo no ha sido entrenado aún.")


class ModelTrainer:
    """
    Orquesta carga de datos, split, entrenamiento y evaluación.
    Principio SRP: solo coordina el ciclo de vida del modelo.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df

    @st.cache_resource(show_spinner=False)
    def train_and_evaluate(_self) -> dict:  # noqa: N805
        X = _self._df[AUDIO_FEATURES]
        y = _self._df[TARGET_COLUMN]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )

        # ── Baseline: Logistic Regression ────────────────────────────────────
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)

        lr = LogisticRegression(class_weight=CLASS_WEIGHT, max_iter=500, random_state=RANDOM_STATE)
        lr.fit(X_train_sc, y_train)
        lr_proba = lr.predict_proba(X_test_sc)[:, 1]
        lr_pred = (lr_proba >= 0.5).astype(int)

        # ── Principal: Random Forest ──────────────────────────────────────────
        rf_clf = RandomForestHitClassifier()
        rf_clf.train(X_train, y_train)
        rf_proba = rf_clf.predict_proba(X_test)
        rf_pred = (rf_proba >= 0.5).astype(int)

        return {
            "classifier": rf_clf,
            "scaler": scaler,
            "lr_model": lr,
            "metrics": {
                "logistic_regression": _self._metrics(y_test, lr_pred, lr_proba),
                "random_forest": _self._metrics(y_test, rf_pred, rf_proba),
            },
            "feature_importances": rf_clf.feature_importances(),
            "X_test": X_test,
            "y_test": y_test,
        }

    @staticmethod
    def _metrics(y_true, y_pred, y_proba) -> dict:
        return {
            "precision": round(precision_score(y_true, y_pred), 4),
            "recall":    round(recall_score(y_true, y_pred), 4),
            "f1":        round(f1_score(y_true, y_pred), 4),
            "roc_auc":   round(roc_auc_score(y_true, y_proba), 4),
        }
