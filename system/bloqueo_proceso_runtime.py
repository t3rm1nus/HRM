"""Exclusión entre procesos: impide dos runtimes HRM simultáneos en la misma máquina.

Usa un bloqueo del sistema operativo sobre un fichero. Si el proceso muere por
cualquier causa (incluido un cierre brusco) el sistema operativo libera el
bloqueo, por lo que nunca queda un cerrojo huérfano que impida arrancar.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import BinaryIO, Callable, Optional

registro = logging.getLogger(__name__)

VARIABLE_RUTA_BLOQUEO = "HRM_LOCK_PATH"
RUTA_BLOQUEO_DEFECTO = Path(__file__).resolve().parents[1] / ".hrm_runtime" / "runtime.lock"


def _bloquear_en_windows(fichero: BinaryIO) -> bool:
    import msvcrt

    fichero.seek(0)
    try:
        msvcrt.locking(fichero.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        return False
    return True


def _desbloquear_en_windows(fichero: BinaryIO) -> None:
    import msvcrt

    fichero.seek(0)
    msvcrt.locking(fichero.fileno(), msvcrt.LK_UNLCK, 1)


def _bloquear_en_posix(fichero: BinaryIO) -> bool:
    import fcntl

    try:
        fcntl.flock(fichero.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _desbloquear_en_posix(fichero: BinaryIO) -> None:
    import fcntl

    fcntl.flock(fichero.fileno(), fcntl.LOCK_UN)


def _elegir_primitivas() -> tuple[Callable[[BinaryIO], bool], Callable[[BinaryIO], None]]:
    if sys.platform == "win32":
        return _bloquear_en_windows, _desbloquear_en_windows
    return _bloquear_en_posix, _desbloquear_en_posix


def obtener_ruta_bloqueo() -> Path:
    ruta = os.getenv(VARIABLE_RUTA_BLOQUEO)
    return Path(ruta) if ruta else RUTA_BLOQUEO_DEFECTO


class BloqueoProcesoRuntime:
    """Cerrojo exclusivo del runtime; ``adquirir`` es no bloqueante."""

    def __init__(self, ruta: Optional[Path] = None) -> None:
        self._ruta = ruta if ruta is not None else obtener_ruta_bloqueo()
        self._fichero: Optional[BinaryIO] = None
        self._bloquear, self._desbloquear = _elegir_primitivas()

    @property
    def adquirido(self) -> bool:
        return self._fichero is not None

    def adquirir(self) -> bool:
        if self.adquirido:
            return True
        self._ruta.parent.mkdir(parents=True, exist_ok=True)
        fichero = open(self._ruta, "a+b")
        if not self._bloquear(fichero):
            fichero.close()
            registro.error("Ya hay otro proceso HRM con el runtime activo (%s)", self._ruta)
            return False
        self._fichero = fichero
        self._anotar_propietario()
        return True

    def liberar(self) -> None:
        if self._fichero is None:
            return
        try:
            self._desbloquear(self._fichero)
        finally:
            self._fichero.close()
            self._fichero = None

    def _anotar_propietario(self) -> None:
        """Escribe el PID solo como ayuda diagnóstica; el bloqueo lo da el SO."""
        self._fichero.seek(0)
        self._fichero.truncate()
        self._fichero.write(str(os.getpid()).encode("ascii"))
        self._fichero.flush()
