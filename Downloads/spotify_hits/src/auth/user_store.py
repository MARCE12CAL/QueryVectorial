# src/auth/user_store.py
"""
Gestión de usuarios con contraseñas hasheadas.
Principio SRP: solo maneja almacenamiento y verificación de credenciales.
Principio OCP: fácil de extender con base de datos sin tocar la lógica de login.
"""

from __future__ import annotations

import bcrypt
from dataclasses import dataclass


@dataclass(frozen=True)
class User:
    username: str
    role: str  # "admin" | "viewer"


class UserStore:
    """
    Almacén en memoria de usuarios.
    En producción se reemplaza por una implementación con DB
    sin cambiar la interfaz (principio DIP).
    """

    def __init__(self) -> None:
        # Usuarios demo con contraseñas hasheadas
        self._users: dict[str, dict] = {
            "admin": {
                "hash": bcrypt.hashpw(b"admin123", bcrypt.gensalt()),
                "role": "admin",
                "display": "Administrador",
            },
            "demo": {
                "hash": bcrypt.hashpw(b"demo2024", bcrypt.gensalt()),
                "role": "viewer",
                "display": "Invitado Demo",
            },
            "profesor": {
                "hash": bcrypt.hashpw(b"spotify", bcrypt.gensalt()),
                "role": "viewer",
                "display": "Profesor",
            },
        }

    def authenticate(self, username: str, password: str) -> User | None:
        """
        Verifica credenciales y devuelve User si son válidas, None si no.
        Tiempo constante para evitar timing attacks.
        """
        record = self._users.get(username)
        if record is None:
            # Comparación dummy para tiempo constante
            bcrypt.checkpw(b"dummy", bcrypt.hashpw(b"dummy", bcrypt.gensalt()))
            return None

        password_bytes = password.encode("utf-8")
        if bcrypt.checkpw(password_bytes, record["hash"]):
            return User(username=username, role=record["role"])
        return None

    def get_display_name(self, username: str) -> str:
        record = self._users.get(username, {})
        return record.get("display", username)
