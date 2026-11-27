"""Sincronización de la cartera con el exchange simulado y actualización del NAV."""
from typing import Any, Dict, Optional

from core.logging import logger

from orquestacion.constantes import SIMBOLOS, SIMBOLO_USDT


async def sincronizar_cartera_inicial(cartera: Any, cliente: Optional[Any]) -> None:
    if not (cliente and cartera):
        return
    logger.info("🔄 Sincronizando PortfolioManager con SimulatedExchangeClient después del bootstrap...")
    try:
        if await cartera.sync_from_exchange_async(cliente):
            logger.info(f"✅ PortfolioManager sincronizado con SimulatedExchangeClient: USDT=${leer_usdt(cliente):.2f}")
        else:
            logger.warning("⚠️ No se pudo sincronizar PortfolioManager con SimulatedExchangeClient")
    except Exception as error:
        logger.error(f"❌ Error sincronizando PortfolioManager: {error}")


def leer_usdt(cliente: Any) -> float:
    balances = cliente.get_balances() if hasattr(cliente, 'get_balances') else {}
    return balances.get(SIMBOLO_USDT, 0)


def resolver_cliente_simulado(gestor_ordenes: Any) -> Optional[Any]:
    if hasattr(gestor_ordenes, 'simulated_client'):
        return gestor_ordenes.simulated_client
    if hasattr(gestor_ordenes, 'client'):
        return gestor_ordenes.client
    return None


def precio_desde_datos(datos_simbolo: Any) -> Optional[float]:
    if isinstance(datos_simbolo, dict) and "close" in datos_simbolo:
        return datos_simbolo["close"]
    if hasattr(datos_simbolo, 'iloc'):
        return datos_simbolo.iloc[-1]["close"]
    return None


def precios_desde_datos(datos: Dict[str, Any]) -> Dict[str, float]:
    precios: Dict[str, float] = {}
    for simbolo in SIMBOLOS:
        precio = precio_desde_datos(datos[simbolo]) if simbolo in datos else None
        if precio is not None:
            precios[simbolo] = precio
    return precios


def obtener_precios_mercado(cliente: Optional[Any], datos: Dict[str, Any]) -> Dict[str, float]:
    if cliente and hasattr(cliente, 'get_market_price'):
        return {simbolo: cliente.get_market_price(simbolo) for simbolo in SIMBOLOS}
    return precios_desde_datos(datos)


async def sincronizar_cartera_tras_ordenes(cartera: Any, cliente: Optional[Any]) -> None:
    if not cliente:
        return
    if await cartera.sync_from_exchange_async(cliente):
        logger.info("✅ Portfolio synced successfully after order execution")
    else:
        logger.error("❌ Portfolio sync failed after order execution")


async def actualizar_tras_ordenes(runtime: Any, ordenes: int, datos: Dict[str, Any]) -> None:
    logger.info(f"🔄 Syncing portfolio after {ordenes} executed orders...")
    cliente = resolver_cliente_simulado(runtime.gestor_ordenes)
    await sincronizar_cartera_tras_ordenes(runtime.cartera, cliente)
    precios = obtener_precios_mercado(cliente, datos)
    if precios:
        await runtime.cartera.update_nav_async(precios)
