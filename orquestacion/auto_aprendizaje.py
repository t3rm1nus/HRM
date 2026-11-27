"""Integración del sistema de autoaprendizaje con el pipeline de trading."""
import traceback
from typing import Any

from comms.config import config
from core.logging import logger
from core.trading_metrics import get_trading_metrics


async def verificar_anti_overfitting(autoaprendizaje: Any) -> None:
    estado = await autoaprendizaje.get_learning_status()
    if estado.get('learning_system', {}).get('anti_overfitting_active', False):
        logger.info("🛡️  Anti-overfitting protection: ACTIVE")
    else:
        logger.warning("⚠️  Anti-overfitting protection not confirmed")


async def inicializar_integracion(runtime: Any) -> Any:
    from auto_learning.integration import AutoLearningIntegration

    autoaprendizaje = AutoLearningIntegration()
    exito = await autoaprendizaje.initialize_integration(
        state_manager=runtime.coordinador,
        order_manager=runtime.gestor_ordenes,
        portfolio_manager=runtime.cartera,
        l2_processor=runtime.procesador_l2,
        trading_metrics=get_trading_metrics(),
        config=config,
    )
    return autoaprendizaje if exito else None


def conectar_puente(runtime: Any, autoaprendizaje: Any) -> None:
    from system.auto_learning_bridge import AutoLearningBridge

    runtime.pipeline.auto_learning_bridge = AutoLearningBridge(autoaprendizaje)
    logger.info("✅ Auto-Learning Bridge conectado al Trading Pipeline")


async def integrar_auto_aprendizaje(runtime: Any) -> None:
    logger.info("🤖 Integrating Auto-Learning System...")
    try:
        autoaprendizaje = await inicializar_integracion(runtime)
        if autoaprendizaje is None:
            logger.warning("⚠️  Auto-Learning System initialization returned False")
            return
        logger.info("✅ Auto-Learning System integrated successfully")
        conectar_puente(runtime, autoaprendizaje)
        await verificar_anti_overfitting(autoaprendizaje)
    except Exception as error:
        logger.error(f"❌ Auto-Learning integration failed: {error}")
        logger.error(traceback.format_exc())
