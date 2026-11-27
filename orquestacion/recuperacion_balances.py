"""Detección de pérdida de estado en el exchange simulado y recuperación de balances."""
import inspect
from typing import Any, Dict, Optional

from core.logging import logger
from storage.perfil_datos import obtener_ruta_cartera

from orquestacion.componentes_base import balances_desde_cartera
from orquestacion.constantes import BALANCES_RESPALDO, MODO_SIMULADO, MONEDAS, SIMBOLO_USDT


async def ejecutar_sync_o_async(funcion: Any, *argumentos: Any) -> Any:
    if inspect.iscoroutinefunction(funcion):
        return await funcion(*argumentos)
    return funcion(*argumentos)


def obtener_cliente_paper(cartera: Any) -> Optional[Any]:
    """Devuelve el cliente solo si la cartera opera sobre un exchange simulado."""
    cliente = getattr(cartera, 'client', None)
    if not cliente:
        return None
    if hasattr(cliente, 'paper_mode'):
        es_paper = cliente.paper_mode
    else:
        es_paper = cartera.mode == MODO_SIMULADO
    return cliente if es_paper else None


async def leer_balances(cliente: Any) -> Optional[Dict[str, float]]:
    if hasattr(cliente, 'get_account_balances'):
        return await ejecutar_sync_o_async(cliente.get_account_balances)
    if hasattr(cliente, 'get_balance'):
        return {m: await ejecutar_sync_o_async(cliente.get_balance, m) for m in MONEDAS}
    return None


def todos_en_cero(balances: Dict[str, float]) -> bool:
    return all(balances.get(moneda, 0.0) == 0.0 for moneda in MONEDAS)


def registrar_posiciones(cartera: Any) -> None:
    portfolio = cartera.portfolio
    logger.info(f"   BTC: {portfolio.get('BTCUSDT', {}).get('position', 0):.6f}")
    logger.info(f"   ETH: {portfolio.get('ETHUSDT', {}).get('position', 0):.6f}")
    logger.info(f"   USDT: {portfolio.get(SIMBOLO_USDT, {}).get('free', 0):.2f}")


def sincronizar_cliente(cliente: Any, balances: Dict[str, float], origen: str) -> None:
    if hasattr(cliente, 'force_reset'):
        cliente.force_reset(balances)
        logger.info(f"✅ SimulatedExchangeClient synchronized with {origen}")


def aplicar_balances_a_cartera(cartera: Any, balances: Dict[str, float]) -> None:
    cartera.portfolio['BTCUSDT'] = {'position': balances['BTC'], 'free': balances['BTC']}
    cartera.portfolio['ETHUSDT'] = {'position': balances['ETH'], 'free': balances['ETH']}
    cartera.portfolio[SIMBOLO_USDT] = {'free': balances[SIMBOLO_USDT]}


def recuperar_desde_perfil(cartera: Any, cliente: Any) -> Optional[str]:
    """Carga la cartera del perfil PAPER activo; devuelve su ruta si tuvo éxito."""
    logger.info("🔧 Attempting to recover state from persistent storage...")
    try:
        if not (hasattr(cartera, 'load_from_json') and cartera.load_from_json()):
            logger.warning("⚠️ Persistent state file exists but has zero balances or is invalid")
            return None
        origen = str(obtener_ruta_cartera(modo=cartera.mode))
        logger.info(f"✅ State recovered from persistent storage: {origen}")
        registrar_posiciones(cartera)
        sincronizar_cliente(cliente, balances_desde_cartera(cartera), "recovered state")
        return origen
    except Exception as error:
        logger.warning(f"⚠️ Failed to load from persistent storage: {error}")
        return None


def extraer_balances_snapshot(snapshot: Dict[str, Any]) -> Dict[str, float]:
    return {
        "BTC": snapshot.get('BTCUSDT', {}).get('position', 0),
        "ETH": snapshot.get('ETHUSDT', {}).get('position', 0),
        SIMBOLO_USDT: snapshot.get(SIMBOLO_USDT, {}).get('free', 0),
    }


def recuperar_desde_snapshot(cartera: Any, cliente: Any, snapshot: Dict[str, Any]) -> Optional[str]:
    logger.info("🔧 Attempting recovery from initial_portfolio_snapshot...")
    try:
        balances = extraer_balances_snapshot(snapshot) if snapshot else {}
        if not any(valor > 0 for valor in balances.values()):
            return None
        logger.info("✅ State recovered from initial_portfolio_snapshot")
        aplicar_balances_a_cartera(cartera, balances)
        sincronizar_cliente(cliente, balances, "initial snapshot")
        return "initial_portfolio_snapshot"
    except Exception as error:
        logger.warning(f"⚠️ Failed to recover from initial snapshot: {error}")
        return None


def aplicar_balances_respaldo(cartera: Any, cliente: Any) -> str:
    logger.warning("⚠️ All recovery methods failed - using hardcoded fallback values")
    try:
        if not hasattr(cliente, 'force_reset'):
            raise RuntimeError("force_reset not available - cannot recover")
        balances = dict(BALANCES_RESPALDO)
        cliente.force_reset(balances)
        aplicar_balances_a_cartera(cartera, balances)
    except Exception as error:
        logger.error(f"❌ Failed to apply hardcoded fallback: {error}")
        raise RuntimeError("State loss - all recovery methods failed")
    return "hardcoded_fallback"


def recuperar_estado_perdido(cartera: Any, cliente: Any, snapshot: Dict[str, Any]) -> str:
    logger.critical("🚨 CRITICAL: All balances are zero - state loss detected!")
    origen = recuperar_desde_perfil(cartera, cliente)
    origen = origen or recuperar_desde_snapshot(cartera, cliente, snapshot)
    origen = origen or aplicar_balances_respaldo(cartera, cliente)
    logger.info(f"🔄 STATE RECOVERY COMPLETED — origen: {origen}")
    registrar_posiciones(cartera)
    cartera.save_to_json()
    logger.info("💾 Recovered state saved to persistent storage")
    return origen


async def verificar_balances(runtime: Any) -> bool:
    """Devuelve False si el ciclo debe saltarse por no poder leer los balances."""
    cliente = obtener_cliente_paper(runtime.cartera)
    if cliente is None:
        return True
    balances = await leer_balances(cliente)
    if balances is None:
        logger.warning("⚠️ Client has no get_account_balances or get_balance method")
        return False
    logger.info(f"   SIM_STATE_ID: {id(cliente)}")
    logger.info(f"   SIM_BALANCES: {balances}")
    if todos_en_cero(balances):
        recuperar_estado_perdido(runtime.cartera, cliente, runtime.snapshot_inicial)
    return True
