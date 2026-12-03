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


async def ejecutar_bucle_principal(runtime: Runtime, evento_apagado: asyncio.Event) -> None:
    marcar_inicio_bucle(runtime)
    acumulados = ContadoresAcumulados()
    ultimo_ciclo = pd.Timestamp.utcnow()
    ciclo_id = 0
    while not evento_apagado.is_set():
        ciclo_id += 1
        ultimo_ciclo = await esperar_cadencia(ultimo_ciclo)
        if evento_apagado.is_set():
            logger.info("🛑 Apagado solicitado durante la espera: se omite el ciclo pendiente")
            break
        try:
            await ejecutar_ciclo(runtime, ciclo_id, acumulados)
        except Exception as error:
            if not await manejar_error_de_ciclo(runtime, error, ciclo_id):
                break
