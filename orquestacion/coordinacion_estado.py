"""Creación del StateCoordinator y adquisición atómica del runtime."""
from api.servicios.servicio_estado_vivo import servicio_estado_vivo
from core.logging import logger
from core.state_manager import inject_state_coordinator
from system.preparar_sesion import preparar_sesion
from system.state_coordinator import StateCoordinator

from orquestacion.constantes import MODO_REAL

MOTIVO_ARRANQUE = "Inicialización del runtime HRM"
COMPONENTE_ARRANQUE = "main"


def preparar_perfil_sesion(modo: str) -> None:
    servicio_estado_vivo.registrar_modo(modo)
    preparar_sesion(es_modo_live=(modo == MODO_REAL))


def crear_coordinador_estado(modo: str) -> StateCoordinator:
    logger.info("🔧 Initializing StateCoordinator...")
    coordinador = StateCoordinator(mode=modo)
    inject_state_coordinator(coordinador)
    servicio_estado_vivo.registrar_coordinador(coordinador)
    logger.info("✅ StateCoordinator injected globally")
    return coordinador


def adquirir_runtime(coordinador: StateCoordinator) -> bool:
    adquirido = coordinador.iniciar_arranque(motivo=MOTIVO_ARRANQUE, componente=COMPONENTE_ARRANQUE)
    if not adquirido:
        logger.error("⛔ Arranque rechazado: ya existe un runtime activo")
    return adquirido
