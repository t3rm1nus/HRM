"""Apagado limpio y gestión de interrupciones y fallos fatales."""
import traceback

from api.servicios.servicio_estado_vivo import servicio_estado_vivo
from core.incremental_signal_verifier import stop_signal_verification
from core.logging import logger
from system.shutdown_manager import shutdown

from orquestacion.modelos import EstadoEjecucion


def guardar_cartera_al_interrumpir(ejecucion: EstadoEjecucion) -> None:
    logger.info("🛑 Shutting down gracefully...")
    cartera = ejecucion.runtime.cartera if ejecucion.runtime else None
    try:
        if cartera:
            cartera.save_to_json()
            logger.info("💾 Portfolio state saved")
    except Exception as error:
        logger.error(f"❌ Error saving portfolio: {error}")


def registrar_fallo_fatal(error: Exception, ejecucion: EstadoEjecucion) -> None:
    logger.critical(f"🚨 FATAL ERROR: {error}")
    if ejecucion.coordinador is not None:
        servicio_estado_vivo.registrar_fallo(error)
    logger.critical(traceback.format_exc())


async def ejecutar_shutdown_global(ejecucion: EstadoEjecucion) -> None:
    logger.info("🧹 Ejecutando shutdown limpio global desde bootstrap...")
    try:
        await shutdown()
        logger.info("✅ Shutdown global completado exitosamente")
    except Exception as error:
        logger.error(f"❌ Error en shutdown global: {error}")
        if ejecucion.coordinador is not None:
            servicio_estado_vivo.registrar_fallo(error)


async def detener_verificacion_senales() -> None:
    try:
        await stop_signal_verification()
        logger.info("✓ Signal verification stopped")
    except Exception as error:
        logger.warning(f"⚠️ Cleanup error: {error}")


async def apagar_runtime(ejecucion: EstadoEjecucion) -> None:
    """Un segundo arranque rechazado no debe apagar el runtime ya existente."""
    if ejecucion.arranque_rechazado:
        logger.warning("Se omite el cleanup porque el runtime ya estaba activo")
        return
    servicio_estado_vivo.registrar_parada()
    await ejecutar_shutdown_global(ejecucion)
    await detener_verificacion_senales()
    if ejecucion.coordinador is not None:
        servicio_estado_vivo.confirmar_parada()
    logger.info("👋 HRM System shutdown complete")
