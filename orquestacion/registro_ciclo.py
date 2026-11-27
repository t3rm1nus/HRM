"""Registro de resúmenes, precios y comparación de cartera por ciclo."""
from typing import Any, Dict

from core.logging import logger
from system.main_helpers import log_portfolio_comparison

from orquestacion.modelos import ContadoresAcumulados

SEPARADOR = "=" * 80


def registrar_resumen_ciclo(ciclo_id: int, resultado: Any) -> None:
    logger.info(SEPARADOR)
    logger.info(f"📊 CYCLE {ciclo_id} SUMMARY")
    logger.info(f"   Signals: {resultado.signals_generated}")
    logger.info(f"   Orders Executed: {resultado.orders_executed}")
    logger.info(f"   Orders Rejected: {resultado.orders_rejected}")
    logger.info(f"   Cooldown Blocked: {resultado.cooldown_blocked}")
    logger.info(f"   Portfolio Value: ${resultado.portfolio_value:.2f}")
    logger.info(f"   L3 Regime: {resultado.l3_regime}")
    logger.info(SEPARADOR)


def registrar_acumulados(ciclo_id: int, acumulados: ContadoresAcumulados) -> None:
    logger.info(f"📈 CUMULATIVE (Cycles 1-{ciclo_id})")
    logger.info(f"   Total Signals: {acumulados.senales}")
    logger.info(f"   Total Orders: {acumulados.ordenes}")
    logger.info(f"   Total Rejected: {acumulados.rechazadas}")
    logger.info(f"   Avg Orders/Cycle: {acumulados.ordenes / ciclo_id:.2f}")
    logger.info(SEPARADOR)


def registrar_precios_actuales(datos: Dict[str, Any]) -> None:
    for simbolo, velas in datos.items():
        if velas is not None and not velas.empty:
            logger.info(f"📊 {simbolo}: ${float(velas.iloc[-1]['close']):.2f}")


async def registrar_comparacion_cartera(runtime: Any, ciclo_id: int, datos: Dict[str, Any]) -> None:
    await log_portfolio_comparison(
        cycle_context=runtime.pipeline.get_cycle_context(),
        portfolio_manager=runtime.cartera,
        cycle_id=ciclo_id,
        market_data=datos,
    )
