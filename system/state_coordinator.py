"""Fuente única de verdad del estado operativo de HRM.

El ciclo de vida (STOPPED, STARTING, RUNNING, PAUSED, STOPPING, ERROR) lo decide
``MaquinaEstadosRuntime``; este coordinador la expone junto con los datos
compartidos (mercado, cartera, L3) que consumen el resto de capas.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from system.difusor_cambios_estado import Observador
from system.estados_runtime import SALUD_POR_ESTADO, EstadoRuntime
from system.maquina_estados_runtime import MaquinaEstadosRuntime

logger = logging.getLogger(__name__)


@dataclass
class SystemState:
    """Estado general compatible con los consumidores legacy."""
    is_ready: bool = False
    health_status: str = "unknown"
    components: Dict[str, Any] = field(default_factory=dict)
    errors: List[Dict[str, Any]] = field(default_factory=list)
    timestamp: Optional[float] = None


class StateCoordinator:
    """Coordina ciclo de vida, componentes y datos compartidos."""
    _instance: Optional["StateCoordinator"] = None
    _instance_lock = threading.RLock()

    def __new__(cls, *args: Any, **kwargs: Any) -> "StateCoordinator":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
            return cls._instance

    @classmethod
    def get_instance(cls) -> "StateCoordinator":
        """Obtiene la única instancia compartida."""
        return cls()

    @classmethod
    def reset_instance(cls, forzar: bool = False) -> bool:
        """Restablece el singleton. Se rechaza con el runtime activo salvo ``forzar``.

        Reiniciar el singleton con el runtime vivo crearía una segunda fuente de
        verdad en STOPPED que contradiría al ciclo real.
        """
        with cls._instance_lock:
            instancia = cls._instance
            if instancia is not None and not forzar and instancia._runtime_activo():
                logger.warning("reset_instance rechazado: el runtime está en %s", instancia.estado_runtime.value)
                return False
            cls._instance = None
            return True

    def __init__(self, mode: str = "simulated", reloj_monotonico: Callable[[], float] = time.monotonic) -> None:
        with self._instance_lock:
            if getattr(self, "_inicializado", False):
                if mode:
                    self.mode = mode
                return
            self.logger = logger
            self.mode = mode
            self._lock = threading.RLock()
            self._maquina = MaquinaEstadosRuntime(reloj_monotonico)
            self.system_state = SystemState(health_status=SALUD_POR_ESTADO[EstadoRuntime.STOPPED])
            self._market_data: Dict[str, Any] = {}
            self._portfolio_state: Dict[str, Any] = {}
            self._total_value = 0.0
            self._l3_output: Dict[str, Any] = {
                "regime": "neutral", "signal": "hold", "confidence": 0.5,
                "strategy_type": "initial", "timestamp": 0.0,
            }
            self._current_prices: Dict[str, float] = {}
            self._inicializado = True

    # Ciclo de vida (delegado en la máquina de estados) -----------------
    @property
    def estado_runtime(self) -> EstadoRuntime:
        return self._maquina.estado

    def _runtime_activo(self) -> bool:
        return self.estado_runtime not in (EstadoRuntime.STOPPED, EstadoRuntime.ERROR)

    def suscribir_cambios_estado(self, observador: Observador) -> None:
        self._maquina.suscribir(observador)

    def desuscribir_cambios_estado(self, observador: Observador) -> None:
        self._maquina.desuscribir(observador)

    def iniciar_arranque(self, motivo: str = "Solicitud de arranque", componente: str = "runtime") -> bool:
        """Adquiere el runtime de forma atómica; rechaza dobles arranques."""
        return self._maquina.solicitar_arranque(motivo, componente)

    def iniciar_ciclo(self, numero_ciclo: int, componente: str = "main") -> None:
        """Marca RUNNING al comenzar un ciclo real, nunca al abrir un WebSocket."""
        self._maquina.iniciar_ciclo(numero_ciclo, componente)

    def registrar_ciclo_completado(self, numero_ciclo: int, componente: str = "main") -> None:
        self._maquina.completar_ciclo(numero_ciclo, componente)

    def omitir_ciclo(self, numero_ciclo: int, motivo: str) -> bool:
        return self._maquina.omitir_ciclo(numero_ciclo, motivo)

    def registrar_error_ciclo(self, error: BaseException, numero_ciclo: int, componente: str = "main") -> None:
        self._maquina.registrar_error_ciclo(error, numero_ciclo, componente)

    def pausar(self, motivo: str = "Pausa solicitada", componente: str = "runtime") -> bool:
        return self._maquina.pausar(motivo, componente)

    def reanudar(self, motivo: str = "Reanudación solicitada", componente: str = "runtime") -> bool:
        return self._maquina.reanudar(motivo, componente)

    def esta_pausado(self) -> bool:
        return self._maquina.esta_pausado()

    def debe_detenerse(self) -> bool:
        return self._maquina.debe_detenerse()

    def iniciar_parada(self, motivo: str = "Parada solicitada", componente: str = "runtime") -> bool:
        """Bloquea nuevos ciclos y comienza el apagado ordenado."""
        return self._maquina.solicitar_parada(motivo, componente)

    def finalizar_parada(self, motivo: str = "Apagado completado", componente: str = "runtime") -> None:
        """Confirma STOPPED solo después de limpiar componentes."""
        self._maquina.completar_parada(motivo, componente)

    def registrar_fallo(self, error: BaseException, componente: str = "runtime") -> None:
        """Publica ERROR ante fallos fatales."""
        self._maquina.registrar_fallo(error, componente)

    def obtener_estado_runtime(self) -> Dict[str, Any]:
        """Instantánea de solo lectura del ciclo de vida."""
        estado = self._maquina.instantanea()
        estado["mode"] = self.mode
        return estado

    # Interfaz legacy ---------------------------------------------------
    def update_state(self, component_name: Any, status: Optional[str] = None, data: Optional[Dict[str, Any]] = None) -> None:
        """Acepta tanto update_state(dict) como update_state(nombre, estado, datos)."""
        with self._lock:
            if isinstance(component_name, dict) and status is None:
                for clave, valor in component_name.items():
                    setattr(self, f"_{clave}", valor)
                return
            if not isinstance(component_name, str) or not status:
                raise ValueError("Se requiere componente y estado")
            self.system_state.components[component_name] = {
                "status": status, "data": data,
                "timestamp": datetime.now(timezone.utc).timestamp(),
            }

    def get_system_state(self) -> SystemState:
        """Copia del estado general; salud y disponibilidad salen del ciclo de vida real."""
        estado = self.estado_runtime
        with self._lock:
            return SystemState(estado is EstadoRuntime.RUNNING, SALUD_POR_ESTADO[estado],
                               dict(self.system_state.components), list(self.system_state.errors),
                               self._marca_tiempo_estado())

    def _marca_tiempo_estado(self) -> float:
        actualizado = self._maquina.instantanea()["updated_at"]
        return datetime.fromisoformat(actualizado).timestamp()

    def get_state(self, state_name: str) -> Any:
        """Mantiene la interfaz current consumida por L3 y portfolio."""
        if state_name != "current":
            self.logger.warning("Estado desconocido: %s", state_name)
            return None
        with self._lock:
            estado = {"market_data": self._market_data, "total_value": self._total_value,
                      "l3_output": self._l3_output}
            if self._portfolio_state:
                estado["portfolio"] = self._portfolio_state
            for clave in ("system_state_type", "system_state_reason", "system_state_metadata", "system_state_timestamp"):
                if hasattr(self, f"_{clave}"):
                    estado[clave] = getattr(self, f"_{clave}")
            return estado

    def update_market_data(self, market_data: Dict[str, Any]) -> None:
        if isinstance(market_data, dict) and market_data:
            with self._lock:
                self._market_data = market_data

    def update_total_value(self, total_value: float) -> None:
        if isinstance(total_value, (int, float)) and total_value >= 0:
            with self._lock:
                self._total_value = float(total_value)

    def update_portfolio_state(self, portfolio_state: Dict[str, Any]) -> None:
        if isinstance(portfolio_state, dict):
            with self._lock:
                self._portfolio_state = portfolio_state

    def update_l3_output(self, l3_output: Dict[str, Any]) -> None:
        if isinstance(l3_output, dict) and {"regime", "signal"} <= l3_output.keys():
            with self._lock:
                self._l3_output = l3_output

    def is_healthy(self) -> bool:
        return self.estado_runtime is EstadoRuntime.RUNNING

    def mark_ready(self) -> None:
        """Compatibilidad legacy: no publica estado; RUNNING solo lo decide un ciclo real."""
        self.logger.warning("mark_ready() ignorado: el estado lo determina el ciclo de vida del runtime")

    def record_error(self, error_msg: str) -> None:
        with self._lock:
            self.system_state.errors.append({"message": error_msg, "timestamp": datetime.now(timezone.utc).timestamp()})

    def update_current_prices(self, current_prices: Dict[str, float]) -> None:
        if isinstance(current_prices, dict):
            with self._lock:
                self._current_prices = dict(current_prices)
