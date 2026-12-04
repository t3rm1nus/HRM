"""Estructuras de datos compartidas por la orquestación."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class ContextoArranque:
    """Dependencias compartidas durante el ensamblado de componentes."""

    coordinador: Any
    modo: str
    gestor_mercado: Any


@dataclass(frozen=True)
class NucleoOperativo:
    """Cartera, órdenes y L2: lo mínimo para operar en paper o live."""

    cartera: Any
    gestor_ordenes: Any
    cliente_simulado: Optional[Any]
    procesador_l2: Any


@dataclass
class Runtime:
    """Componentes vivos del sistema de trading y su estado compartido."""

    coordinador: Any
    modo: str
    gestor_mercado: Any
    generador_orderflow: Optional[Any]
    cartera: Any
    gestor_ordenes: Any
    procesador_l2: Any
    rotador: Any
    pipeline: Any
    recuperacion_errores: Any
    estado: Dict[str, Any]
    snapshot_inicial: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EstadoEjecucion:
    """Lo imprescindible para apagar de forma limpia aunque falle el arranque."""

    coordinador: Optional[Any] = None
    runtime: Optional[Runtime] = None
    arranque_rechazado: bool = False
    evento_apagado: Optional[Any] = None
    servicios: Optional[Any] = None
    bloqueo: Optional[Any] = None


@dataclass
class ContadoresAcumulados:
    """Totales de todos los ciclos ejecutados."""

    senales: int = 0
    ordenes: int = 0
    rechazadas: int = 0
    bloqueadas_cooldown: int = 0

    def acumular(self, resultado: Any) -> None:
        self.senales += resultado.signals_generated
        self.ordenes += resultado.orders_executed
        self.rechazadas += resultado.orders_rejected
        self.bloqueadas_cooldown += resultado.cooldown_blocked


@dataclass(frozen=True)
class ResultadoOrderflow:
    """Señales de order flow de un ciclo y si deben saltarse el L1 clásico."""

    senales: Dict[str, Any] = field(default_factory=dict)
    override: bool = False
