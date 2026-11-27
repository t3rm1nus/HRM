"""Despliegue inicial de posiciones al arrancar."""
from typing import Any, Dict, List

from core.data_validator import validate_market_data
from core.logging import logger


async def ejecutar_ordenes_iniciales(runtime: Any, ordenes: List[Any]) -> None:
    procesadas = await runtime.gestor_ordenes.execute_orders(ordenes)
    await runtime.cartera.update_from_orders_async(procesadas)
    logger.info(f"✅ Bootstrap deployment completed: {len(procesadas)} orders executed")


async def desplegar_bootstrap(runtime: Any, datos: Dict[str, Any]) -> bool:
    ordenes = await runtime.rotador.calculate_bootstrap_deployment(datos)
    if not ordenes:
        return False
    logger.info(f"🔥 Bootstrap deployment: {len(ordenes)} orders will be executed")
    await ejecutar_ordenes_iniciales(runtime, ordenes)
    return True


async def desplegar_inicial(runtime: Any, datos: Dict[str, Any]) -> bool:
    logger.info("⏸️ No bootstrap deployment needed - checking initial deployment")
    ordenes = await runtime.rotador.calculate_initial_deployment(datos)
    if not ordenes:
        logger.info("⚠️ No initial deployment needed")
        return False
    procesadas = await runtime.gestor_ordenes.execute_orders(ordenes)
    await runtime.cartera.update_from_orders_async(procesadas)
    logger.info(f"✅ Initial deployment: {len(procesadas)} orders")
    return True


async def calcular_y_ejecutar_despliegue(runtime: Any, datos: Dict[str, Any]) -> bool:
    if await desplegar_bootstrap(runtime, datos):
        return True
    return await desplegar_inicial(runtime, datos)


async def desplegar_posiciones_iniciales(runtime: Any, datos: Dict[str, Any]) -> bool:
    """Devuelve True si se ejecutó algún despliegue; marca el fin del bootstrap."""
    if not validate_market_data(datos):
        logger.warning("⚠️ Skipping deployment - invalid market data")
        return False
    logger.info("🚀 Calculating bootstrap deployment...")
    try:
        ejecutado = await calcular_y_ejecutar_despliegue(runtime, datos)
    except Exception as error:
        logger.error(f"❌ Deployment failed: {error}")
        return False
    if ejecutado:
        runtime.pipeline.mark_bootstrap_completed(current_cycle=0)
    return ejecutado
