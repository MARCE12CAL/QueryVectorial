# app.py
"""
Punto de entrada de la aplicación Streamlit.
Principio SRP: solo decide qué página mostrar según el estado de autenticación.
Ejecutar con: streamlit run app.py
"""

import streamlit as st

from src.auth import AuthService
from src.config import DATASET_PATH
from src.data import SpotifyDataLoader
from src.models import ModelTrainer
from pages import render_dashboard, render_login


def _configure_page() -> None:
    st.set_page_config(
        page_title="Spotify Hits Lab",
        page_icon="🎵",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def _load_data_and_model():
    """
    Carga y entrena con caché de Streamlit.
    Se ejecuta solo una vez por sesión de servidor.
    """
    loader = SpotifyDataLoader(DATASET_PATH)

    with st.spinner("⏳ Cargando dataset de Spotify..."):
        df = loader.load()

    trainer = ModelTrainer(df)
    with st.spinner("🤖 Entrenando modelos (Random Forest + Logistic Regression)..."):
        results = trainer.train_and_evaluate()

    return df, results


def main() -> None:
    _configure_page()

    if not AuthService.is_authenticated():
        render_login()
        st.stop()

    df, results = _load_data_and_model()
    render_dashboard(df, results)


if __name__ == "__main__":
    main()
