"""Modelo del ciclo de vida del runtime de HRM: estados, transiciones y eventos.

Este módulo solo contiene datos y reglas puras. No tiene estado mutable ni
dependencias del resto del sistema, de modo que cualquier capa (runtime, API,
publicadores) puede importarlo sin ciclos.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, FrozenSet

TOPICO_ESTADO = "runtime.estado"
TOPICO_COMANDO = "runtime.comando"


class EstadoRuntime(str, Enum):
    """Estados explícitos del ciclo de vida. Son los únicos publicables."""

    STOPPED = "STOPPED"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    STOPPING = "STOPPING"
    ERROR = "ERROR"


TRANSICIONES_VALIDAS: Dict[EstadoRuntime, FrozenSet[EstadoRuntime]] = {
    # STOPPED -> ERROR cubre un fallo anterior a haber adquirido el runtime.
    EstadoRuntime.STOPPED: frozenset({EstadoRuntime.STARTING, EstadoRuntime.ERROR}),
    EstadoRuntime.STARTING: frozenset(
        {EstadoRuntime.RUNNING, EstadoRuntime.STOPPING, EstadoRuntime.ERROR}
    ),
    EstadoRuntime.RUNNING: frozenset(
        {EstadoRuntime.PAUSED, EstadoRuntime.STOPPING, EstadoRuntime.ERROR}
    ),
    EstadoRuntime.PAUSED: frozenset(
        {EstadoRuntime.RUNNING, EstadoRuntime.STOPPING, EstadoRuntime.ERROR}
    ),
    EstadoRuntime.STOPPING: frozenset({EstadoRuntime.STOPPED, EstadoRuntime.ERROR}),
    # ERROR -> RUNNING solo se usa en errores recuperables (el bucle sigue vivo).
    EstadoRuntime.ERROR: frozenset(
        {EstadoRuntime.STARTING, EstadoRuntime.RUNNING, EstadoRuntime.STOPPING}
    ),
}

SALUD_POR_ESTADO: Dict[EstadoRuntime, str] = {
    EstadoRuntime.STOPPED: "stopped",
    EstadoRuntime.STARTING: "initializing",
    EstadoRuntime.RUNNING: "healthy",
    EstadoRuntime.PAUSED: "paused",
    EstadoRuntime.STOPPING: "stopping",
    EstadoRuntime.ERROR: "unhealthy",
}


class TransicionNoPermitida(RuntimeError):
    """La operación solicitada no es válida desde el estado actual."""


class CicloEnCurso(RuntimeError):
    """Se intentó abrir un ciclo mientras otro seguía sin cerrarse."""


@dataclass(frozen=True)
class EventoCambioEstado:
    """Registro inmutable de un cambio de estado: cuándo, por qué y quién."""

    secuencia: int
    estado: str
    estado_anterior: str
    marca_tiempo: str
    motivo: str
    componente: str

    def a_diccionario(self) -> Dict[str, Any]:
        """Formato público estable (claves en inglés, como el resto del contrato API)."""
        return {
            "sequence": self.secuencia,
            "state": self.estado,
            "previous_state": self.estado_anterior,
            "timestamp": self.marca_tiempo,
            "reason": self.motivo,
            "component": self.componente,
        }


def transicion_permitida(actual: EstadoRuntime, nuevo: EstadoRuntime) -> bool:
    return nuevo in TRANSICIONES_VALIDAS[actual]
