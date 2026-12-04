"""Apagado limpio y gestión de interrupciones y fallos fatales."""
import traceback

from api.servicios.servicio_estado_vivo import servicio_estado_vivo
from core.incremental_signal_verifier import stop_signal_verification
from core.logging import logger
from system.shutdown_manager import shutdown

from system.estados_runtime import EstadoRuntime

from orquestacion.coordinacion_estado import liberar_bloqueo_de_proceso
from orquestacion.modelos import EstadoEjecucion
from orquestacion.servicios_ciclo_vida import detener_servicios_ciclo_vida

COMPONENTE = "main"
ESTADOS_QUE_EXIGEN_PARADA_PREVIA = (EstadoRuntime.STARTING, EstadoRuntime.RUNNING, EstadoRuntime.PAUSED)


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


def registrar_arranque_abortado(ejecucion: EstadoEjecucion, motivo: str) -> None:
    """Un arranque que no llega a operar es un fallo visible, no un apagado limpio."""
    if ejecucion.coordinador is not None:
        servicio_estado_vivo.registrar_fallo(RuntimeError(motivo))


def registrar_interrupcion_del_usuario(ejecucion: EstadoEjecucion, motivo: str) -> None:
    """Ctrl+C o cancelación son paradas pedidas, no cierres inesperados."""
    if ejecucion.coordinador is not None:
        ejecucion.coordinador.iniciar_parada(motivo, COMPONENTE)


def hay_parada_solicitada(ejecucion: EstadoEjecucion) -> bool:
    evento = ejecucion.evento_apagado
    return (evento is not None and evento.is_set()) or ejecucion.coordinador.debe_detenerse()


def registrar_cierre_inesperado(ejecucion: EstadoEjecucion) -> None:
    """Si el runtime termina sin que nadie lo pidiera, el estado debe reflejar el fallo."""
    coordinador = ejecucion.coordinador
    if coordinador is None or hay_parada_solicitada(ejecucion):
        return
    if coordinador.estado_runtime in ESTADOS_QUE_EXIGEN_PARADA_PREVIA:
        coordinador.registrar_fallo(RuntimeError("El runtime terminó sin solicitud de parada"), COMPONENTE)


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


async def liberar_servicios_y_bloqueo(ejecucion: EstadoEjecucion) -> None:
    """Pase lo que pase antes, no se deja ni el publicador ni el cerrojo de proceso."""
    try:
        if ejecucion.servicios is not None:
            await detener_servicios_ciclo_vida(ejecucion.servicios)
            ejecucion.servicios = None
    except Exception as error:
        logger.error(f"❌ Error deteniendo los servicios de ciclo de vida: {error}")
    finally:
        liberar_bloqueo_de_proceso(ejecucion)


async def apagar_runtime(ejecucion: EstadoEjecucion) -> None:
    """Un segundo arranque rechazado no debe apagar el runtime ya existente."""
    if ejecucion.arranque_rechazado:
        logger.warning("Se omite el cleanup porque el runtime ya estaba activo")
        return
    try:
        registrar_cierre_inesperado(ejecucion)
        servicio_estado_vivo.registrar_parada()
        await ejecutar_shutdown_global(ejecucion)
        await detener_verificacion_senales()
        if ejecucion.coordinador is not None:
            servicio_estado_vivo.confirmar_parada()
    finally:
        await liberar_servicios_y_bloqueo(ejecucion)
    logger.info("👋 HRM System shutdown complete")
