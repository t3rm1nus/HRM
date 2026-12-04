"""Máquina de estados del ciclo de vida del runtime de HRM.

Es la única autoridad sobre en qué estado está el runtime. Garantiza:
- solo transiciones válidas (ver ``TRANSICIONES_VALIDAS``);
- un único runtime y un único ciclo abierto a la vez;
- RUNNING solo cuando un ciclo ha comenzado de verdad;
- historial de cambios con fecha, motivo y componente;
- notificación a observadores fuera del lock.
"""
from __future__ import annotations

import functools
import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, Optional, Tuple

from system.difusor_cambios_estado import DifusorCambiosEstado, Observador
from system.estados_runtime import (
    CicloEnCurso,
    EstadoRuntime,
    EventoCambioEstado,
    TransicionNoPermitida,
    transicion_permitida,
)

registro = logging.getLogger(__name__)

LIMITE_HISTORIAL = 200
MOTIVO_INICIAL = "El runtime todavía no ha arrancado"
COMPONENTE_INICIAL = "StateCoordinator"


def ahora_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _con_notificacion(metodo: Callable[..., Any]) -> Callable[..., Any]:
    """Ejecuta la operación bajo lock y entrega los eventos ya fuera de él."""

    @functools.wraps(metodo)
    def envoltorio(self: "MaquinaEstadosRuntime", *args: Any, **kwargs: Any) -> Any:
        try:
            with self._bloqueo:
                return metodo(self, *args, **kwargs)
        finally:
            self._difusor.entregar()

    return envoltorio


class MaquinaEstadosRuntime:
    """Estado operativo del runtime con transiciones atómicas y observables."""

    def __init__(
        self,
        reloj_monotonico: Callable[[], float] = time.monotonic,
        limite_historial: int = LIMITE_HISTORIAL,
    ) -> None:
        self._bloqueo = threading.RLock()
        self._difusor = DifusorCambiosEstado()
        self._reloj = reloj_monotonico
        self._historial: Deque[EventoCambioEstado] = deque(maxlen=limite_historial)
        self._secuencia = 0
        self._estado = EstadoRuntime.STOPPED
        self._motivo = MOTIVO_INICIAL
        self._componente = COMPONENTE_INICIAL
        self._actualizado_en = ahora_iso()
        self._reanudacion: Optional[Tuple[str, str]] = None
        self._recuperable = True
        self._ultimo_error: Optional[str] = None
        self._reiniciar_actividad()

    # Observadores -----------------------------------------------------
    def suscribir(self, observador: Observador) -> None:
        self._difusor.suscribir(observador)

    def desuscribir(self, observador: Observador) -> None:
        self._difusor.desuscribir(observador)

    # Consultas (solo lectura, no alteran el funcionamiento) -----------
    @property
    def estado(self) -> EstadoRuntime:
        with self._bloqueo:
            return self._estado

    def esta_pausado(self) -> bool:
        """True si hay una pausa vigente (no una reanudación ya solicitada)."""
        with self._bloqueo:
            return self._estado is EstadoRuntime.PAUSED and self._reanudacion is None

    def debe_detenerse(self) -> bool:
        """True si el bucle no debe seguir: parada en curso o fallo fatal."""
        with self._bloqueo:
            return self._estado is EstadoRuntime.STOPPING or self._es_fallo_fatal()

    def puede_abrir_ciclo(self) -> bool:
        with self._bloqueo:
            return self._ciclo_permitido_en_estado_actual()

    def instantanea(self) -> Dict[str, Any]:
        """Copia consistente del estado; el llamante no puede alterar el original."""
        with self._bloqueo:
            return {
                "state": self._estado.value,
                "trading_active": self._estado is EstadoRuntime.RUNNING,
                "started_at": self._iniciado_en,
                "started_monotonic": self._iniciado_monotonico,
                "updated_at": self._actualizado_en,
                "reason": self._motivo,
                "component": self._componente,
                "cycle_count": self._ciclos_completados,
                "cycle_in_progress": self._ciclo_en_curso,
                "last_cycle_at": self._ultimo_ciclo_en,
                "last_cycle_monotonic": self._ultimo_ciclo_monotonico,
                "last_error": self._ultimo_error,
                "recoverable": self._recuperable,
                "sequence": self._secuencia,
                "history": [evento.a_diccionario() for evento in self._historial],
            }

    # Arranque ---------------------------------------------------------
    @_con_notificacion
    def solicitar_arranque(self, motivo: str, componente: str) -> bool:
        """Adquiere el runtime de forma atómica; rechaza arranques concurrentes."""
        if not self._admite_arranque():
            registro.warning("Arranque rechazado: runtime en %s", self._estado.value)
            return False
        self._reiniciar_actividad()
        self._ultimo_error = None
        self._recuperable = True
        self._iniciado_en = ahora_iso()
        self._iniciado_monotonico = self._reloj()
        self._transicionar(EstadoRuntime.STARTING, motivo, componente)
        return True

    # Ciclos -----------------------------------------------------------
    @_con_notificacion
    def iniciar_ciclo(self, numero: int, componente: str) -> None:
        """Abre un ciclo. Publica RUNNING solo aquí, nunca antes de que haya ciclo."""
        if not self._ciclo_permitido_en_estado_actual():
            raise TransicionNoPermitida(
                f"No se puede iniciar un ciclo con runtime en {self._estado.value}"
            )
        if self._ciclo_en_curso:
            raise CicloEnCurso(f"El ciclo {self._ciclo_actual} sigue abierto; no se abre el {numero}")
        self._promover_a_running_si_corresponde(numero, componente)
        self._ciclo_en_curso = True
        self._ciclo_actual = numero

    @_con_notificacion
    def completar_ciclo(self, numero: int, componente: str) -> None:
        """Cierra un ciclo con éxito; un ciclo correcto confirma la recuperación."""
        if not self._ciclo_en_curso:
            raise TransicionNoPermitida("No hay ningún ciclo en curso que completar")
        self._cerrar_ciclo()
        self._ciclos_completados = int(numero)
        self._ultimo_ciclo_en = ahora_iso()
        self._ultimo_ciclo_monotonico = self._reloj()
        if self._estado is EstadoRuntime.ERROR and self._recuperable:
            self._transicionar(
                EstadoRuntime.RUNNING, f"Ciclo {numero} completado; recuperación confirmada", componente
            )

    @_con_notificacion
    def omitir_ciclo(self, numero: int, motivo: str) -> bool:
        """Cierra un ciclo que no hizo trabajo (p. ej. sin datos). Idempotente."""
        if not self._ciclo_en_curso:
            return False
        registro.debug("Ciclo %s omitido: %s", numero, motivo)
        self._cerrar_ciclo()
        return True

    @_con_notificacion
    def registrar_error_ciclo(self, error: BaseException, numero: int, componente: str) -> None:
        """Un fallo de ciclo recuperable publica ERROR; el bucle puede seguir vivo."""
        self._cerrar_ciclo()
        self._ultimo_error = str(error)
        if self._estado in (EstadoRuntime.STARTING, EstadoRuntime.RUNNING):
            self._recuperable = True
            self._transicionar(EstadoRuntime.ERROR, f"Error en ciclo {numero}: {error}", componente)
        else:
            registro.warning("Error en ciclo %s con runtime en %s: %s", numero, self._estado.value, error)

    # Pausa y reanudación ---------------------------------------------
    @_con_notificacion
    def pausar(self, motivo: str, componente: str) -> bool:
        """Pausa cooperativa: el ciclo en curso termina, no se abren más."""
        if self._estado is EstadoRuntime.PAUSED and self._reanudacion is not None:
            self._reanudacion = None
            return True
        if self._estado is not EstadoRuntime.RUNNING:
            return False
        self._transicionar(EstadoRuntime.PAUSED, motivo, componente)
        return True

    @_con_notificacion
    def reanudar(self, motivo: str, componente: str) -> bool:
        """Solicita reanudar. RUNNING se publica cuando comienza el siguiente ciclo."""
        if self._estado is not EstadoRuntime.PAUSED or self._reanudacion is not None:
            return False
        self._reanudacion = (str(motivo), str(componente))
        return True

    # Parada -----------------------------------------------------------
    @_con_notificacion
    def solicitar_parada(self, motivo: str, componente: str) -> bool:
        """Bloquea nuevos ciclos y publica STOPPING. Devuelve False si no procede."""
        if self._estado in (EstadoRuntime.STOPPED, EstadoRuntime.STOPPING) or self._es_fallo_fatal():
            return False
        self._reanudacion = None
        self._transicionar(EstadoRuntime.STOPPING, motivo, componente)
        return True

    @_con_notificacion
    def completar_parada(self, motivo: str, componente: str) -> None:
        """Confirma STOPPED tras limpiar; un fallo fatal permanece visible como ERROR."""
        if self._estado is EstadoRuntime.STOPPED:
            return
        if self._es_fallo_fatal():
            self._cerrar_actividad()
            return
        if self._estado is not EstadoRuntime.STOPPING:
            self._transicionar(EstadoRuntime.STOPPING, "Iniciando apagado ordenado", componente)
        self._transicionar(EstadoRuntime.STOPPED, motivo, componente)
        self._cerrar_actividad()

    # Fallos -----------------------------------------------------------
    @_con_notificacion
    def registrar_fallo(self, error: BaseException, componente: str) -> None:
        """Fallo fatal: publica ERROR no recuperable (o escala uno recuperable)."""
        self._cerrar_ciclo()
        self._ultimo_error = str(error)
        if self._es_fallo_fatal():
            return
        self._recuperable = False
        self._transicionar(EstadoRuntime.ERROR, f"Fallo fatal: {error}", componente)

    # Reglas internas (siempre bajo lock) ------------------------------
    def _es_fallo_fatal(self) -> bool:
        return self._estado is EstadoRuntime.ERROR and not self._recuperable

    def _admite_arranque(self) -> bool:
        return self._estado is EstadoRuntime.STOPPED or self._es_fallo_fatal()

    def _ciclo_permitido_en_estado_actual(self) -> bool:
        if self._estado in (EstadoRuntime.STARTING, EstadoRuntime.RUNNING):
            return True
        if self._estado is EstadoRuntime.ERROR:
            return self._recuperable
        return self._estado is EstadoRuntime.PAUSED and self._reanudacion is not None

    def _promover_a_running_si_corresponde(self, numero: int, componente: str) -> None:
        if self._estado is EstadoRuntime.STARTING:
            self._transicionar(EstadoRuntime.RUNNING, f"Comienza el ciclo operativo {numero}", componente)
        elif self._estado is EstadoRuntime.PAUSED:
            motivo, solicitante = self._reanudacion or ("", componente)
            self._reanudacion = None
            self._transicionar(EstadoRuntime.RUNNING, f"Reanudado: {motivo}", solicitante)

    def _cerrar_ciclo(self) -> None:
        self._ciclo_en_curso = False
        self._ciclo_actual = None

    def _cerrar_actividad(self) -> None:
        """Deja de contar actividad viva pero conserva los contadores para consulta."""
        self._cerrar_ciclo()
        self._iniciado_en = None
        self._iniciado_monotonico = None
        self._ultimo_ciclo_monotonico = None

    def _reiniciar_actividad(self) -> None:
        self._iniciado_en: Optional[str] = None
        self._iniciado_monotonico: Optional[float] = None
        self._ciclos_completados = 0
        self._ciclo_en_curso = False
        self._ciclo_actual: Optional[int] = None
        self._ultimo_ciclo_en: Optional[str] = None
        self._ultimo_ciclo_monotonico: Optional[float] = None

    def _transicionar(self, nuevo: EstadoRuntime, motivo: str, componente: str) -> None:
        actual = self._estado
        if nuevo is not actual and not transicion_permitida(actual, nuevo):
            raise TransicionNoPermitida(f"Transición no permitida: {actual.value} -> {nuevo.value}")
        self._secuencia += 1
        evento = EventoCambioEstado(
            secuencia=self._secuencia,
            estado=nuevo.value,
            estado_anterior=actual.value,
            marca_tiempo=ahora_iso(),
            motivo=str(motivo),
            componente=str(componente),
        )
        self._aplicar(evento, nuevo)
        registro.info("Runtime %s -> %s [%s] %s", actual.value, nuevo.value, evento.componente, evento.motivo)

    def _aplicar(self, evento: EventoCambioEstado, nuevo: EstadoRuntime) -> None:
        self._estado = nuevo
        self._motivo = evento.motivo
        self._componente = evento.componente
        self._actualizado_en = evento.marca_tiempo
        self._historial.append(evento)
        self._difusor.encolar(evento)
