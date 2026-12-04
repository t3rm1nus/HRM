"""Entrega ordenada de eventos de cambio de estado a los observadores.

Los observadores se invocan siempre fuera del lock de la máquina de estados,
de modo que un observador lento o defectuoso nunca bloquea una transición.
"""
from __future__ import annotations

import logging
import threading
from collections import deque
from typing import Callable, Deque, List, Optional

from system.estados_runtime import EventoCambioEstado

registro = logging.getLogger(__name__)

Observador = Callable[[EventoCambioEstado], None]


class DifusorCambiosEstado:
    """Cola de eventos con entrega serializada y en orden de secuencia."""

    def __init__(self) -> None:
        self._observadores: List[Observador] = []
        self._cola: Deque[EventoCambioEstado] = deque()
        self._bloqueo_cola = threading.Lock()
        self._bloqueo_entrega = threading.RLock()

    def suscribir(self, observador: Observador) -> None:
        with self._bloqueo_cola:
            if observador not in self._observadores:
                self._observadores.append(observador)

    def desuscribir(self, observador: Observador) -> None:
        with self._bloqueo_cola:
            if observador in self._observadores:
                self._observadores.remove(observador)

    def encolar(self, evento: EventoCambioEstado) -> None:
        with self._bloqueo_cola:
            self._cola.append(evento)

    def entregar(self) -> None:
        """Entrega todos los eventos pendientes; solo un hilo entrega a la vez."""
        with self._bloqueo_entrega:
            evento = self._extraer_siguiente()
            while evento is not None:
                self._notificar(evento)
                evento = self._extraer_siguiente()

    def _extraer_siguiente(self) -> Optional[EventoCambioEstado]:
        with self._bloqueo_cola:
            return self._cola.popleft() if self._cola else None

    def _notificar(self, evento: EventoCambioEstado) -> None:
        with self._bloqueo_cola:
            observadores = tuple(self._observadores)
        for observador in observadores:
            self._notificar_uno(observador, evento)

    @staticmethod
    def _notificar_uno(observador: Observador, evento: EventoCambioEstado) -> None:
        try:
            observador(evento)
        except Exception:
            registro.exception("Observador de estado falló con el evento %s", evento.secuencia)
