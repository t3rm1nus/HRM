"""Gestores de posición, ExecutionGateway y pipeline de trading."""
from typing import Any, Tuple

from core.config import is_paper_mode
from core.incremental_signal_verifier import get_signal_verifier
from core.logging import logger
from core.position_rotator import AutoRebalancer, PositionRotator
from l1_operational.execution_gateway import ExecutionGateway
from system.error_recovery_manager import ErrorRecoveryManager
from system.trading_pipeline_manager import TradingPipelineManager

from orquestacion.modelos import ContextoArranque


def crear_gestores_posicion(cartera: Any, modo: str) -> Tuple[PositionRotator, AutoRebalancer]:
    logger.info("🔧 Initializing position management...")
    rotador = PositionRotator(portfolio_manager=cartera, mode=modo)
    rebalanceador = AutoRebalancer(portfolio_manager=cartera, mode=modo)
    logger.info(f"✅ Position managers ready (mode: {modo}, paper_mode: {is_paper_mode(modo)})")
    return rotador, rebalanceador


def crear_gateway_de_ejecucion(cartera: Any, gestor_ordenes: Any) -> ExecutionGateway:
    """Punto único de ejecución de órdenes con los gestores ya inicializados."""
    gateway = ExecutionGateway(cartera, gestor_ordenes)
    logger.info("✅ ExecutionGateway creado")
    return gateway


def crear_pipeline_trading(
    contexto: ContextoArranque, nucleo: Any, gestores_posicion: Tuple[Any, Any],
) -> TradingPipelineManager:
    logger.info("🔧 Initializing TradingPipelineManager...")
    rotador, rebalanceador = gestores_posicion
    pipeline = TradingPipelineManager(
        portfolio_manager=nucleo.cartera,
        order_manager=nucleo.gestor_ordenes,
        execution_gateway=crear_gateway_de_ejecucion(nucleo.cartera, nucleo.gestor_ordenes),
        l2_processor=nucleo.procesador_l2,
        position_rotator=rotador,
        auto_rebalancer=rebalanceador,
        signal_verifier=get_signal_verifier(),
        state_coordinator=contexto.coordinador,
        mode=contexto.modo,
    )
    logger.info(f"✅ TradingPipelineManager ready (mode: {contexto.modo})")
    return pipeline


def crear_recuperacion_errores() -> ErrorRecoveryManager:
    logger.info("🔧 Initializing ErrorRecoveryManager...")
    recuperacion = ErrorRecoveryManager()
    logger.info("✅ ErrorRecoveryManager ready")
    return recuperacion
