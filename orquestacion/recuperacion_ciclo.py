"""Recuperación inteligente ante errores de un ciclo de trading."""
import asyncio
from typing import Any

from api.servicios.servicio_estado_vivo import servicio_estado_vivo
from core.logging import logger
from system.error_recovery_manager import RecoveryActionType

from orquestacion.constantes import SEGUNDOS_ESPERA_ERROR
from orquestacion.modelos import Runtime


def registrar_pasos_recuperacion(accion: Any) -> None:
    logger.warning("🔄 Resetting component...")
    for paso in accion.recovery_steps_taken:
        logger.info(f"  ✓ {paso}")


async def aplicar_recuperacion(runtime: Runtime, error: Exception, ciclo_id: int) -> bool:
    """Devuelve False si el error no es recuperable y hay que detener el bucle."""
    if runtime.recuperacion_errores is None:
        logger.warning("⚠️ ErrorRecovery not available, using default wait")
        await asyncio.sleep(SEGUNDOS_ESPERA_ERROR)
        return True
    accion = await runtime.recuperacion_errores.handle_cycle_error(
        error=error, state=runtime.estado, cycle_id=ciclo_id
    )
    if accion.action == RecoveryActionType.SHUTDOWN:
        logger.critical("🛑 Unrecoverable error - shutting down")
        return False
    if accion.action == RecoveryActionType.RESET_COMPONENT:
        registrar_pasos_recuperacion(accion)
    await asyncio.sleep(accion.wait_seconds)
    return True


async def manejar_error_de_ciclo(runtime: Runtime, error: Exception, ciclo_id: int) -> bool:
    """Devuelve True si el bucle debe continuar."""
    logger.error(f"❌ Cycle {ciclo_id} error: {error}")
    servicio_estado_vivo.registrar_error_ciclo(ciclo_id, error)
    try:
        continuar = await aplicar_recuperacion(runtime, error, ciclo_id)
    except Exception as error_recuperacion:
        logger.error(f"❌ Recovery failed: {error_recuperacion}")
        await asyncio.sleep(SEGUNDOS_ESPERA_ERROR)
        return True
    if not continuar:
        servicio_estado_vivo.registrar_fallo(error)
    return continuar
