# src/auth/auth_service.py
"""
Servicio de autenticación para Streamlit.
Principio SRP: gestiona solo el estado de sesión y flujo de login.
"""

from __future__ import annotations

import streamlit as st
from .user_store import User, UserStore


class AuthService:
    """Maneja el estado de autenticación en st.session_state."""

    _SESSION_KEY = "authenticated_user"
    _store = UserStore()

    @classmethod
    def login(cls, username: str, password: str) -> bool:
        user = cls._store.authenticate(username.strip().lower(), password)
        if user:
            st.session_state[cls._SESSION_KEY] = user
            return True
        return False

    @classmethod
    def logout(cls) -> None:
        st.session_state.pop(cls._SESSION_KEY, None)
        st.rerun()

    @classmethod
    def get_current_user(cls) -> User | None:
        return st.session_state.get(cls._SESSION_KEY)

    @classmethod
    def is_authenticated(cls) -> bool:
        return cls.get_current_user() is not None

    @classmethod
    def get_display_name(cls) -> str:
        user = cls.get_current_user()
        if user is None:
            return ""
        return cls._store.get_display_name(user.username)
