"""Un ciclo completo de trading: datos, order flow, pipeline, sincronización y registro."""
import asyncio
from typing import Any, Dict, Optional

from api.servicios.servicio_estado_vivo import servicio_estado_vivo
from api.servicios.servicio_mercado import servicio_mercado
from core.logging import logger

from orquestacion.constantes import CICLOS_ENTRE_RESUMENES, SEGUNDOS_POR_CICLO
from orquestacion.modelos import ContadoresAcumulados, Runtime
from orquestacion.orderflow import aplicar_orderflow_al_estado, procesar_orderflow
from orquestacion.recuperacion_balances import verificar_balances
from orquestacion.registro_ciclo import (
    registrar_acumulados,
    registrar_comparacion_cartera,
    registrar_precios_actuales,
    registrar_resumen_ciclo,
)
from orquestacion.sincronizacion import actualizar_tras_ordenes


async def obtener_datos_ciclo(runtime: Runtime, ciclo_id: int) -> Optional[Dict[str, Any]]:
    """Devuelve None, tras esperar, si no hay datos utilizables este ciclo."""
    try:
        datos = await runtime.gestor_mercado.get_data_with_fallback()
        if datos and len(datos) > 0:
            runtime.estado["market_data"] = datos
            await servicio_mercado.notificar_datos(datos)
            return datos
        logger.warning(f"⚠️ Cycle {ciclo_id}: No market data, skipping")
    except Exception as error:
        logger.error(f"❌ Cycle {ciclo_id}: Market data error: {error}")
    await asyncio.sleep(SEGUNDOS_POR_CICLO)
    return None


async def procesar_pipeline(runtime: Runtime, datos: Dict[str, Any], ciclo_id: int) -> Any:
    aplicar_orderflow_al_estado(runtime.estado, await procesar_orderflow(runtime, datos, ciclo_id))
    resultado = await runtime.pipeline.process_trading_cycle(
        state=runtime.estado, market_data=datos, cycle_id=ciclo_id
    )
    runtime.estado["total_value"] = resultado.portfolio_value
    return resultado


def registrar_resumen_periodico(ciclo_id: int, resultado: Any, acumulados: ContadoresAcumulados) -> None:
    if ciclo_id % CICLOS_ENTRE_RESUMENES != 0:
        return
    registrar_resumen_ciclo(ciclo_id, resultado)
    registrar_acumulados(ciclo_id, acumulados)


async def ejecutar_ciclo(runtime: Runtime, ciclo_id: int, acumulados: ContadoresAcumulados) -> None:
    servicio_estado_vivo.registrar_inicio_ciclo(ciclo_id)
    logger.info(f"🔍 Cycle {ciclo_id}: Checking SimulatedExchangeClient state")
    if not await verificar_balances(runtime):
        return
    datos = await obtener_datos_ciclo(runtime, ciclo_id)
    if datos is None:
        return
    resultado = await procesar_pipeline(runtime, datos, ciclo_id)
    acumulados.acumular(resultado)
    if resultado.orders_executed > 0:
        await actualizar_tras_ordenes(runtime, resultado.orders_executed, datos)
    registrar_resumen_periodico(ciclo_id, resultado, acumulados)
    registrar_precios_actuales(datos)
    await registrar_comparacion_cartera(runtime, ciclo_id, datos)
    await servicio_estado_vivo.notificar_ciclo(ciclo_id)
