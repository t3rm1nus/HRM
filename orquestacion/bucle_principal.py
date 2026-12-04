"""Bucle principal de trading con cadencia fija de un ciclo cada pocos segundos."""
import asyncio

import pandas as pd

from api.servicios.servicio_estado_vivo import servicio_estado_vivo
from core.logging import logger

from orquestacion.ciclo_trading import ejecutar_ciclo
from orquestacion.constantes import SEGUNDOS_POR_CICLO
from orquestacion.modelos import ContadoresAcumulados, Runtime
from orquestacion.recuperacion_ciclo import manejar_error_de_ciclo


async def esperar_cadencia(ultimo_ciclo: pd.Timestamp) -> pd.Timestamp:
    """Garantiza el intervalo mínimo entre ciclos y devuelve el nuevo instante de referencia."""
    transcurrido = (pd.Timestamp.utcnow() - ultimo_ciclo).total_seconds()
    if transcurrido < SEGUNDOS_POR_CICLO:
        espera = SEGUNDOS_POR_CICLO - transcurrido
        logger.debug(f"⏱️ Waiting {espera:.2f}s for 3-second cycle")
        await asyncio.sleep(espera)
    return pd.Timestamp.utcnow()


def marcar_inicio_bucle(runtime: Runtime) -> None:
    logger.info("🔄 Starting main trading loop...")
    logger.info("=" * 80)
    servicio_estado_vivo.registrar_cartera(runtime.cartera)
    servicio_estado_vivo.registrar_inicio_bucle()


def bucle_debe_continuar(evento_apagado: asyncio.Event) -> bool:
    """El bucle termina con el evento de apagado, una parada en curso o un fallo fatal."""
    return not evento_apagado.is_set() and not servicio_estado_vivo.runtime_debe_detenerse()


async def esperar_mientras_este_pausado(evento_apagado: asyncio.Event) -> None:
    """Con el runtime en PAUSED no se abre ningún ciclo; se sigue atento al apagado."""
    while servicio_estado_vivo.esta_pausado() and not evento_apagado.is_set():
        await asyncio.sleep(SEGUNDOS_POR_CICLO)


async def ejecutar_ciclo_protegido(runtime: Runtime, ciclo_id: int, acumulados: ContadoresAcumulados) -> bool:
    """Ejecuta un ciclo y lo cierra siempre. Devuelve False si el bucle debe terminar."""
    try:
        await ejecutar_ciclo(runtime, ciclo_id, acumulados)
    except Exception as error:
        return await manejar_error_de_ciclo(runtime, error, ciclo_id)
    finally:
        servicio_estado_vivo.cerrar_ciclo_pendiente(ciclo_id)
    return True


async def ejecutar_bucle_principal(runtime: Runtime, evento_apagado: asyncio.Event) -> None:
    marcar_inicio_bucle(runtime)
    acumulados = ContadoresAcumulados()
    ultimo_ciclo = pd.Timestamp.utcnow()
    ciclo_id = 0
    while bucle_debe_continuar(evento_apagado):
        await esperar_mientras_este_pausado(evento_apagado)
        if not bucle_debe_continuar(evento_apagado):
            break
        ciclo_id += 1
        ultimo_ciclo = await esperar_cadencia(ultimo_ciclo)
        if not bucle_debe_continuar(evento_apagado):
            logger.info("🛑 Apagado solicitado durante la espera: se omite el ciclo pendiente")
            break
        if not await ejecutar_ciclo_protegido(runtime, ciclo_id, acumulados):
            break
