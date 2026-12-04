"""Publica cada cambio real de estado del runtime en el bus de mensajes y en el WebSocket.

Es el productor de eventos de estado: solo emite cuando la máquina de estados
confirma una transición. Un cliente WebSocket conectado no genera ni altera
estado. Los eventos se entregan en orden mediante una única tarea consumidora,
que se drena y se espera al apagar para no dejar tareas colgadas.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable, Dict, Optional

from comms.message_bus import Message, MessageBus
from system.estados_runtime import TOPICO_ESTADO, EventoCambioEstado

registro = logging.getLogger(__name__)

PLAZO_DRENAJE_SEGUNDOS = 5.0
_CENTINELA = object()

ConstructorEstadoPublico = Callable[[], Dict[str, Any]]
EmisorWebSocket = Callable[[Dict[str, Any]], Awaitable[Any]]


class PublicadorEstadoRuntime:
    """Convierte transiciones confirmadas en mensajes del bus y eventos WebSocket."""

    def __init__(
        self,
        bus: MessageBus,
        emitir_en_websocket: EmisorWebSocket,
        construir_estado_publico: ConstructorEstadoPublico,
        plazo_drenaje: float = PLAZO_DRENAJE_SEGUNDOS,
        proteger_tarea: Optional[Callable[["asyncio.Task[None]"], None]] = None,
    ) -> None:
        self._proteger_tarea = proteger_tarea
        self._bus = bus
        self._emitir_en_websocket = emitir_en_websocket
        self._construir_estado_publico = construir_estado_publico
        self._plazo_drenaje = plazo_drenaje
        self._coordinador: Optional[Any] = None
        self._bucle: Optional[asyncio.AbstractEventLoop] = None
        self._cola: Optional["asyncio.Queue[Any]"] = None
        self._tarea: Optional["asyncio.Task[None]"] = None

    @property
    def activo(self) -> bool:
        return self._tarea is not None and not self._tarea.done()

    def iniciar(self, coordinador: Any) -> None:
        """Debe invocarse dentro del bucle asyncio que ejecutará la publicación."""
        if self.activo:
            raise RuntimeError("El publicador de estado ya está iniciado")
        self._bucle = asyncio.get_running_loop()
        self._cola = asyncio.Queue()
        self._tarea = asyncio.create_task(self._consumir(), name="publicador-estado-runtime")
        if self._proteger_tarea is not None:
            self._proteger_tarea(self._tarea)
        self._coordinador = coordinador
        coordinador.suscribir_cambios_estado(self._al_cambiar_estado)

    async def detener(self) -> None:
        """Entrega lo pendiente, cierra la tarea y espera a los handlers del bus."""
        if self._tarea is None:
            return
        self._coordinador.desuscribir_cambios_estado(self._al_cambiar_estado)
        self._encolar_desde_cualquier_hilo(_CENTINELA)
        await self._esperar_cierre_de_tarea()
        await self._bus.esperar_pendientes(self._plazo_drenaje)
        self._tarea = None

    # Productor (puede llamarse desde cualquier hilo) -------------------
    def _al_cambiar_estado(self, evento: EventoCambioEstado) -> None:
        self._encolar_desde_cualquier_hilo(evento)

    def _encolar_desde_cualquier_hilo(self, elemento: Any) -> None:
        try:
            self._bucle.call_soon_threadsafe(self._cola.put_nowait, elemento)
        except RuntimeError:
            registro.warning("Bucle cerrado: se descarta un evento de estado")

    # Consumidor --------------------------------------------------------
    async def _consumir(self) -> None:
        while True:
            elemento = await self._cola.get()
            if elemento is _CENTINELA:
                return
            await self._difundir(elemento)

    async def _difundir(self, evento: EventoCambioEstado) -> None:
        await self._publicar_en_bus(evento)
        await self._publicar_en_websocket()

    async def _publicar_en_bus(self, evento: EventoCambioEstado) -> None:
        try:
            await self._bus.publish(Message(topic=TOPICO_ESTADO, payload=evento.a_diccionario()))
        except Exception:
            registro.exception("No se pudo publicar el estado %s en el bus", evento.estado)

    async def _publicar_en_websocket(self) -> None:
        try:
            await self._emitir_en_websocket(self._construir_estado_publico())
        except Exception:
            registro.exception("No se pudo emitir el estado por WebSocket")

    async def _esperar_cierre_de_tarea(self) -> None:
        _, pendientes = await asyncio.wait({self._tarea}, timeout=self._plazo_drenaje)
        if pendientes:
            registro.error("El publicador de estado no drenó a tiempo; se cancela")
            self._tarea.cancel()
        await asyncio.gather(self._tarea, return_exceptions=True)
