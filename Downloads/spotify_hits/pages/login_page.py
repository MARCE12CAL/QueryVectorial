# pages/login_page.py
"""
Página de login con diseño morado oscuro.
Principio SRP: solo renderiza el formulario y delega autenticación a AuthService.
"""

from __future__ import annotations

import streamlit as st
from src.auth import AuthService
from src.config import THEME


def render_login() -> None:
    """Renderiza la pantalla de login completa."""

    st.markdown(_login_css(), unsafe_allow_html=True)

    # Contenedor centrado
    col_l, col_c, col_r = st.columns([1, 1.4, 1])
    with col_c:
        st.markdown('<div class="login-card">', unsafe_allow_html=True)

        # Logo / icono
        st.markdown(
            '<div class="login-logo">🎵</div>'
            '<h1 class="login-title">Laboratorio de Hits</h1>'
            '<p class="login-sub">Spotify · Analytics · ML</p>',
            unsafe_allow_html=True,
        )

        st.markdown("---")

        # Formulario
        username = st.text_input(
            "Usuario",
            placeholder="Ingresa tu usuario",
            key="login_user",
        )
        password = st.text_input(
            "Contraseña",
            type="password",
            placeholder="Ingresa tu contraseña",
            key="login_pass",
        )

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button("Iniciar sesión →", use_container_width=True, type="primary"):
            if not username or not password:
                st.error("Por favor completa todos los campos.")
            elif AuthService.login(username, password):
                st.success("¡Bienvenido!")
                st.rerun()
            else:
                st.error("Usuario o contraseña incorrectos.")

        # Credenciales demo
        st.markdown(
            '<div class="login-hint">'
            '<b>Accesos demo:</b><br>'
            'admin / admin123 &nbsp;·&nbsp; demo / demo2024 &nbsp;·&nbsp; profesor / spotify'
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown("</div>", unsafe_allow_html=True)


def _login_css() -> str:
    t = THEME
    return f"""
    <style>
    /* Fondo general */
    [data-testid="stAppViewContainer"] {{
        background: linear-gradient(135deg, {t['bg_dark']} 0%, #2A1A4A 100%);
        min-height: 100vh;
    }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stSidebar"] {{ display: none; }}

    /* Tarjeta login */
    .login-card {{
        background: {t['bg_card']};
        border: 1px solid {t['primary']}55;
        border-radius: 16px;
        padding: 2.5rem 2rem;
        margin-top: 3rem;
        box-shadow: 0 8px 40px rgba(107,72,176,0.25);
    }}

    .login-logo {{
        font-size: 3rem;
        text-align: center;
        margin-bottom: 0.5rem;
    }}
    .login-title {{
        text-align: center;
        color: {t['text']};
        font-size: 1.6rem;
        font-weight: 700;
        margin: 0;
    }}
    .login-sub {{
        text-align: center;
        color: {t['text_muted']};
        font-size: 0.8rem;
        letter-spacing: 3px;
        text-transform: uppercase;
        margin-bottom: 0;
    }}

    /* Inputs */
    [data-testid="stTextInput"] input {{
        background: {t['bg_input']} !important;
        border: 1px solid {t['primary']}66 !important;
        border-radius: 8px !important;
        color: {t['text']} !important;
    }}
    [data-testid="stTextInput"] input:focus {{
        border-color: {t['primary']} !important;
        box-shadow: 0 0 0 2px {t['primary']}44 !important;
    }}

    /* Botón primario */
    [data-testid="stButton"] > button[kind="primary"] {{
        background: {t['primary']} !important;
        border: none !important;
        border-radius: 8px !important;
        color: white !important;
        font-weight: 600 !important;
        padding: 0.65rem !important;
        transition: background 0.2s !important;
    }}
    [data-testid="stButton"] > button[kind="primary"]:hover {{
        background: {t['primary_light']} !important;
    }}

    .login-hint {{
        margin-top: 1.5rem;
        background: {t['bg_dark']};
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-size: 0.75rem;
        color: {t['text_muted']};
        border: 1px solid {t['primary']}33;
        text-align: center;
        line-height: 1.8;
    }}
    .login-hint b {{ color: {t['text']}; }}
    </style>
    """
