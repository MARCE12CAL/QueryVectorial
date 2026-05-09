# src/models/base.py
"""
Interfaz abstracta de clasificador.
Principio ISP: contrato mínimo necesario.
Principio DIP: el dashboard depende de esta abstracción, no de sklearn.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class HitClassifier(ABC):
    """Contrato que todo clasificador de hits debe cumplir."""

    @abstractmethod
    def train(self, X: pd.DataFrame, y: pd.Series) -> None: ...

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...

    @abstractmethod
    def feature_importances(self) -> pd.Series: ...

    @abstractmethod
    def is_trained(self) -> bool: ...
