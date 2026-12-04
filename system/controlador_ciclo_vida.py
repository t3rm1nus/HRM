"""Atiende comandos de ciclo de vida recibidos por el bus de mensajes.

Los componentes no modifican el estado directamente: publican un comando en
``TOPICO_COMANDO`` y este controlador lo valida contra la máquina de estados.
No existe comando de arranque ni de modo LIVE: el arranque pertenece al proceso.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict

from comms.message_bus import Message, MessageBus
from system.estados_runtime import TOPICO_COMANDO

registro = logging.getLogger(__name__)

COMPONENTE_DESCONOCIDO = "bus"
MOTIVO_DEFECTO = "Comando recibido por el bus"

SolicitudApagado = Callable[[], None]


class ControladorCicloVida:
    """Traduce comandos del bus en operaciones del coordinador de estado."""

    def __init__(self, coordinador: Any, bus: MessageBus, solicitar_apagado: SolicitudApagado) -> None:
        self._coordinador = coordinador
        self._bus = bus
        self._solicitar_apagado = solicitar_apagado
        self._comandos: Dict[str, Callable[[str, str], Any]] = {
            "pausar": self._pausar,
            "reanudar": self._reanudar,
            "detener": self._detener,
        }

    async def conectar(self) -> None:
        await self._bus.subscribe(TOPICO_COMANDO, self.atender_comando)

    async def desconectar(self) -> None:
        await self._bus.unsubscribe(TOPICO_COMANDO, self.atender_comando)

    async def atender_comando(self, mensaje: Message) -> None:
        """Nunca propaga excepciones: el bus las perdería en una tarea suelta."""
        try:
            self._ejecutar(mensaje.payload)
        except Exception:
            registro.exception("Comando de ciclo de vida fallido: %s", mensaje.payload)

    def _ejecutar(self, payload: Dict[str, Any]) -> None:
        comando = str(payload.get("comando", "")).lower()
        manejador = self._comandos.get(comando)
        if manejador is None:
            registro.warning("Comando de ciclo de vida desconocido: %r", comando)
            return
        motivo = str(payload.get("motivo") or MOTIVO_DEFECTO)
        componente = str(payload.get("componente") or COMPONENTE_DESCONOCIDO)
        aceptado = manejador(motivo, componente)
        if aceptado is False:
            registro.warning("Comando %r rechazado en el estado actual", comando)

    def _pausar(self, motivo: str, componente: str) -> bool:
        return self._coordinador.pausar(motivo, componente)

    def _reanudar(self, motivo: str, componente: str) -> bool:
        return self._coordinador.reanudar(motivo, componente)

    def _detener(self, motivo: str, componente: str) -> bool:
        aceptado = self._coordinador.iniciar_parada(motivo, componente)
        if aceptado:
            self._solicitar_apagado()
        return aceptado
