"""Servicios que sostienen el ciclo de vida: bus de mensajes, publicador y controlador."""
from dataclasses import dataclass
from typing import Any, Dict

from api.servicios.servicio_estado_vivo import servicio_estado_vivo
from api.servicios.servicio_websockets import EventoTipo, servicio_websockets
from comms.message_bus import MessageBus
from system.controlador_ciclo_vida import ControladorCicloVida
from system.publicador_estado_runtime import PublicadorEstadoRuntime
from system.shutdown_manager import registrar_tarea_protegida


@dataclass(frozen=True)
class ServiciosCicloVida:
    """Piezas que deben detenerse al apagar para no dejar tareas colgadas."""

    bus: MessageBus
    publicador: PublicadorEstadoRuntime
    controlador: ControladorCicloVida


async def emitir_estado_en_websocket(estado: Dict[str, Any]) -> None:
    await servicio_websockets.publicar(EventoTipo.ESTADO, estado)


async def iniciar_servicios_ciclo_vida(coordinador: Any, evento_apagado: Any) -> ServiciosCicloVida:
    """Debe invocarse antes del arranque para que STARTING también se publique."""
    bus = MessageBus()
    publicador = PublicadorEstadoRuntime(
        bus, emitir_estado_en_websocket, servicio_estado_vivo.obtener_estado_sistema,
        proteger_tarea=registrar_tarea_protegida,
    )
    publicador.iniciar(coordinador)
    controlador = ControladorCicloVida(coordinador, bus, evento_apagado.set)
    await controlador.conectar()
    return ServiciosCicloVida(bus, publicador, controlador)


async def detener_servicios_ciclo_vida(servicios: ServiciosCicloVida) -> None:
    """Orden: dejar de recibir comandos, drenar el publicador y esperar al bus."""
    await servicios.controlador.desconectar()
    await servicios.publicador.detener()
