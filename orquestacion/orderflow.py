"""Captura de order flow y generación de señales basadas en bid_ask_imbalance."""
import asyncio
from typing import Any, Dict, Optional

from core.logging import logger
from l1_operational.order_flow_capture import create_and_start_order_flow_capture
from l1_operational.orderflow_signal_generator import create_order_flow_signal_generator
from system.shutdown_manager import register_component_for_shutdown

from orquestacion.constantes import (
    ACCIONES_ORDERFLOW,
    CICLOS_ENTRE_RESUMENES,
    CONFIANZA_MINIMA_ORDERFLOW,
    DIRECTORIO_ORDERFLOW,
    RAIZ_PROYECTO,
    SEGUNDOS_ESPERA_ORDERFLOW,
    SIMBOLOS,
)
from orquestacion.modelos import ResultadoOrderflow


def registrar_features_orderflow(captura: Any) -> None:
    for simbolo in SIMBOLOS:
        features = captura.get_current_features(simbolo)
        if not features:
            logger.warning(f"⚠️ OrderFlow {simbolo}: No hay features disponibles aún")
            continue
        logger.info(
            f"📊 OrderFlow {simbolo}: spread={features['spread_bps']:.2f}bps, "
            f"imbalance={features['bid_ask_imbalance']:.3f}"
        )


async def arrancar_captura(captura_directorio: str) -> Any:
    captura = await create_and_start_order_flow_capture(
        symbols=list(SIMBOLOS), data_dir=captura_directorio, use_polling=True
    )
    register_component_for_shutdown('order_flow_capture', captura)
    (RAIZ_PROYECTO / captura_directorio).mkdir(parents=True, exist_ok=True)
    return captura


async def iniciar_captura_orderflow() -> Optional[Any]:
    logger.info("🌊 Inicializando OrderFlowCapture (L1 Perfecto)...")
    try:
        captura = await arrancar_captura(DIRECTORIO_ORDERFLOW)
        logger.info("✅ OrderFlowCapture iniciado y registrado para shutdown (modo POLLING)")
        await asyncio.sleep(SEGUNDOS_ESPERA_ORDERFLOW)
        registrar_features_orderflow(captura)
        return captura
    except Exception as error:
        logger.error(f"❌ OrderFlowCapture initialization failed: {error}")
        logger.warning("⚠️ Continuando sin OrderFlowCapture - L1 no tendrá datos de flujo de órdenes")
        return None


def crear_generador_orderflow(captura: Optional[Any]) -> Optional[Any]:
    logger.info("🌊 Inicializando OrderFlowSignalGenerator...")
    if captura is None:
        logger.warning("⚠️ OrderFlowSignalGenerator no inicializado - OrderFlowCapture no disponible")
        return None
    try:
        generador = create_order_flow_signal_generator(order_flow_capture=captura)
        register_component_for_shutdown('order_flow_signal_generator', generador)
        logger.info("✅ OrderFlowSignalGenerator inicializado y registrado para shutdown")
        return generador
    except Exception as error:
        logger.error(f"❌ OrderFlowSignalGenerator initialization failed: {error}")
        logger.warning("⚠️ Continuando sin OrderFlowSignalGenerator")
        return None


def actualizar_posiciones_orderflow(generador: Any, cartera: Any) -> None:
    for simbolo in SIMBOLOS:
        if cartera:
            posicion = cartera.portfolio.get(simbolo, {}).get('position', 0)
            generador.update_position_state(simbolo, posicion > 0)


def activa_override(senal: Any) -> bool:
    return senal.action in ACCIONES_ORDERFLOW and senal.confidence > CONFIANZA_MINIMA_ORDERFLOW


async def generar_senales(generador: Any, datos: Dict[str, Any]) -> ResultadoOrderflow:
    senales: Dict[str, Any] = {}
    override = False
    for simbolo in SIMBOLOS:
        if simbolo not in datos:
            continue
        senales[simbolo] = await generador.get_signal(simbolo)
        if activa_override(senales[simbolo]):
            override = True
            logger.info(
                f"🌊 ORDERFLOW OVERRIDE: {simbolo} {senales[simbolo].action.upper()} "
                f"(conf={senales[simbolo].confidence:.2f}) - Bypass L1 clásico"
            )
    return ResultadoOrderflow(senales=senales, override=override)


def registrar_resumen_orderflow(resultado: ResultadoOrderflow, ciclo_id: int) -> None:
    if ciclo_id % CICLOS_ENTRE_RESUMENES != 0 or not resultado.senales:
        return
    logger.info("🌊 OrderFlow Signals Status:")
    for simbolo, senal in resultado.senales.items():
        logger.info(
            f"   {simbolo}: {senal.action.upper()} "
            f"(imb={senal.imbalance_current:.3f}, conf={senal.confidence:.2f})"
        )


async def procesar_orderflow(runtime: Any, datos: Dict[str, Any], ciclo_id: int) -> ResultadoOrderflow:
    """Devuelve el resultado vacío si no hay generador o si algo falla."""
    if runtime.generador_orderflow is None:
        return ResultadoOrderflow()
    try:
        actualizar_posiciones_orderflow(runtime.generador_orderflow, runtime.cartera)
        resultado = await generar_senales(runtime.generador_orderflow, datos)
        registrar_resumen_orderflow(resultado, ciclo_id)
        return resultado
    except Exception as error:
        logger.warning(f"⚠️ OrderFlow signal generation error: {error}")
        return ResultadoOrderflow()


def aplicar_orderflow_al_estado(estado: Dict[str, Any], resultado: ResultadoOrderflow) -> None:
    estado['orderflow_override'] = resultado.override
    if resultado.override:
        estado['orderflow_signals'] = {s: sig.to_dict() for s, sig in resultado.senales.items()}
    else:
        estado.pop('orderflow_signals', None)
