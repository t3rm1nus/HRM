"""Creación, calentamiento y verificación de los datos de mercado."""
import asyncio
import time
from typing import Any, Dict, Optional

from api.servicios.servicio_mercado import servicio_mercado
from core.logging import logger
from system.market_data_manager import MarketDataManager
from system.shutdown_manager import register_component_for_shutdown

from orquestacion.constantes import (
    SEGUNDOS_ESTABILIZACION_MERCADO,
    SEGUNDOS_REINTENTO_WARMUP,
    SIMBOLO_PRINCIPAL,
    SIMBOLOS,
    TIMEFRAME_WARMUP,
    VELAS_WARMUP,
)


def construir_gestor_mercado(simbolos: tuple, con_respaldo: bool) -> MarketDataManager:
    return MarketDataManager(symbols=list(simbolos), fallback_enabled=con_respaldo)


def reintentar_gestor_mercado(error_inicial: Exception) -> MarketDataManager:
    logger.error(f"❌ MarketDataManager initialization failed: {error_inicial}")
    logger.info("⏳ Waiting 2 seconds for system to stabilize before retry...")
    time.sleep(SEGUNDOS_ESTABILIZACION_MERCADO)
    try:
        gestor = construir_gestor_mercado((SIMBOLO_PRINCIPAL,), con_respaldo=False)
    except Exception as error_respaldo:
        logger.critical(f"🚨 FATAL: MarketDataManager fallback initialization also failed: {error_respaldo}")
        raise RuntimeError(
            f"MarketDataManager cannot be initialized. Original error: {error_inicial}, "
            f"Fallback error: {error_respaldo}"
        )
    logger.warning("⚠️ Using fallback MarketDataManager initialization (BTCUSDT only, no fallback)")
    return gestor


def crear_gestor_mercado() -> MarketDataManager:
    logger.info("🔧 Initializing MarketDataManager...")
    try:
        gestor = construir_gestor_mercado(SIMBOLOS, con_respaldo=True)
        logger.info("✅ MarketDataManager initialized successfully")
    except Exception as error_inicial:
        gestor = reintentar_gestor_mercado(error_inicial)
    register_component_for_shutdown('market_data_manager', gestor)
    servicio_mercado.registrar_gestor(gestor)
    return gestor


async def calentar_datos_mercado(gestor: MarketDataManager) -> bool:
    if await gestor.warmup_all_symbols(timeframe=TIMEFRAME_WARMUP, limit=VELAS_WARMUP):
        return True
    for simbolo in SIMBOLOS:
        logger.warning(f"⚠️ Warmup fallido, intentando {simbolo}...")
        if await gestor.force_warmup(symbol=simbolo, timeframe=TIMEFRAME_WARMUP, limit=VELAS_WARMUP):
            return True
    return False


async def reintentar_warmup(gestor: MarketDataManager) -> Optional[Dict[str, Any]]:
    logger.critical("🚨 FAIL FAST: market_data está vacío después de bootstrap/warmup")
    logger.critical("   No hay datos de mercado - NO se entrará al trading loop")
    logger.critical("   Intentando reintentar warmup...")
    await asyncio.sleep(SEGUNDOS_REINTENTO_WARMUP)
    exito = await gestor.force_warmup(symbol=SIMBOLO_PRINCIPAL, timeframe=TIMEFRAME_WARMUP, limit=VELAS_WARMUP)
    if not exito:
        logger.critical("❌ Retry warmup falló - abortando")
        return None
    logger.info("✅ Retry warmup exitoso - continuando al trading loop")
    return await gestor.get_data_with_fallback()


async def asegurar_datos_mercado(gestor: MarketDataManager) -> Optional[Dict[str, Any]]:
    """Devuelve los datos tras el warmup, o None si no hay forma de obtenerlos."""
    logger.info("🔥 Ejecutando warmup de todos los símbolos...")
    await calentar_datos_mercado(gestor)
    datos = await gestor.get_data_with_fallback()
    if not datos or len(datos) == 0:
        return await reintentar_warmup(gestor)
    return datos


async def cargar_datos_iniciales(gestor: MarketDataManager) -> Dict[str, Any]:
    logger.info("🔄 Fetching initial market data...")
    try:
        datos = await gestor.get_data_with_fallback()
    except Exception as error:
        logger.error(f"❌ Market data fetch failed: {error}")
        return {}
    if not datos or len(datos) == 0:
        logger.warning("⚠️ No market data available, but continuing with empty data")
        return {}
    logger.info(f"✅ Market data ready: {len(datos)} symbols")
    return datos
