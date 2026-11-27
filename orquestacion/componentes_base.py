"""Obtención o creación de cartera, gestor de órdenes y procesador L2."""
from typing import Any, Dict, Optional, Tuple

from comms.config import config
from core.logging import logger
from core.portfolio_manager import PortfolioManager
from l1_operational.binance_client import BinanceClient
from l1_operational.order_manager import OrderManager
from l2_tactic.tactical_signal_processor import L2TacticProcessor
from system.bootstrap import SystemBootstrap, bootstrap_simulated_exchange
from system.shutdown_manager import register_component_for_shutdown

from orquestacion.constantes import SIMBOLO_USDT
from orquestacion.modelos import ContextoArranque


def ejecutar_bootstrap_sistema() -> Dict[str, Any]:
    """Devuelve los componentes del bootstrap, o {} si este falla."""
    logger.info("🔧 Running SystemBootstrap...")
    try:
        contexto = SystemBootstrap().initialize_system()
    except Exception as error:
        logger.error(f"❌ SystemBootstrap failed: {error}")
        logger.warning("⚠️ Using manual fallback initialization")
        return {}
    logger.info("✅ SystemBootstrap completed - StateCoordinator sin cambios")
    return contexto.components if hasattr(contexto, 'components') else {}


async def inicializar_cartera_async(cartera: PortfolioManager) -> None:
    if not hasattr(cartera, 'initialize_async'):
        return
    try:
        await cartera.initialize_async()
        logger.info("✅ PortfolioManager initialized asynchronously")
    except Exception as error:
        logger.warning(f"⚠️ Async initialization failed: {error}")


async def crear_cartera(gestor_mercado: Any, modo: str) -> PortfolioManager:
    cliente_binance = BinanceClient()
    register_component_for_shutdown('binance_client', cliente_binance)
    cartera = PortfolioManager(
        exchange_client=cliente_binance, market_data_manager=gestor_mercado, mode=modo
    )
    await inicializar_cartera_async(cartera)
    logger.info("✅ PortfolioManager created with MarketDataManager injected")
    return cartera


def inyectar_gestor_mercado_si_falta(cartera: Any, gestor_mercado: Any) -> None:
    if getattr(cartera, 'market_data_manager', None) is None:
        cartera.market_data_manager = gestor_mercado
        logger.info("✅ MarketDataManager injected into existing PortfolioManager")


async def obtener_cartera(componentes: Dict[str, Any], contexto: ContextoArranque) -> Any:
    cartera = componentes.get('portfolio_manager')
    if cartera is None:
        cartera = await crear_cartera(contexto.gestor_mercado, contexto.modo)
        componentes['portfolio_manager'] = cartera
        return cartera
    inyectar_gestor_mercado_si_falta(cartera, contexto.gestor_mercado)
    logger.info("✅ PortfolioManager from bootstrap")
    return cartera


def balances_desde_cartera(cartera: Any) -> Dict[str, float]:
    portfolio = cartera.portfolio
    return {
        "BTC": portfolio.get("BTCUSDT", {}).get("position", 0.0),
        "ETH": portfolio.get("ETHUSDT", {}).get("position", 0.0),
        SIMBOLO_USDT: portfolio.get(SIMBOLO_USDT, {}).get("free", 0.0),
    }


def restaurar_exchange_desde_perfil(cliente: Any, cartera: Any) -> None:
    if not (cliente and cartera and getattr(cartera, "_estado_paper_restaurado", False)):
        return
    balances = balances_desde_cartera(cartera)
    cliente.force_reset(balances)
    logger.info("✅ Exchange simulado restaurado desde el perfil PAPER: {}", balances)


def crear_gestor_ordenes(contexto: ContextoArranque, cartera: Any) -> Tuple[OrderManager, Any]:
    cliente_simulado = bootstrap_simulated_exchange(config)
    restaurar_exchange_desde_perfil(cliente_simulado, cartera)
    gestor = OrderManager(
        contexto.coordinador, cartera, mode=contexto.modo, simulated_client=cliente_simulado
    )
    logger.info("✅ OrderManager created manually with simulated client")
    return gestor, cliente_simulado


def obtener_gestor_ordenes(
    componentes: Dict[str, Any], contexto: ContextoArranque, cartera: Any,
) -> Tuple[Any, Optional[Any]]:
    gestor = componentes.get('order_manager')
    if gestor is None:
        gestor, cliente = crear_gestor_ordenes(contexto, cartera)
        componentes['order_manager'] = gestor
        return gestor, cliente
    logger.info("✅ OrderManager from bootstrap")
    return gestor, getattr(gestor, 'simulated_client', None)


def obtener_procesador_l2(componentes: Dict[str, Any]) -> Any:
    procesador = componentes.get('l2_processor')
    if procesador is None:
        procesador = L2TacticProcessor()
        componentes['l2_processor'] = procesador
        logger.info("✅ L2TacticProcessor created manually")
    else:
        logger.info("✅ L2TacticProcessor from bootstrap")
    return procesador
