"""Política de seguridad PAPER/LIVE: LIVE solo con confirmación explícita."""
import asyncio
import os

from core.logging import logger

from orquestacion.constantes import (
    BINANCE_LIVE,
    BINANCE_PAPER,
    CAPITAL_DESCONOCIDO,
    MODO_REAL,
    MODO_SIMULADO,
    SEGUNDOS_CANCELAR_LIVE,
    TEXTO_FALSO,
    TEXTO_VERDADERO,
    VARIABLE_CAPITAL_INICIAL,
    VARIABLE_MODO_BINANCE,
    VARIABLE_PAPER,
    VARIABLE_TRADING_LIVE,
)


def leer_variable(nombre: str, por_defecto: str) -> str:
    return os.getenv(nombre, por_defecto).lower()


def forzar_modo_paper() -> None:
    os.environ[VARIABLE_PAPER] = TEXTO_VERDADERO
    os.environ[VARIABLE_MODO_BINANCE] = BINANCE_PAPER


def binance_en_live() -> bool:
    return leer_variable(VARIABLE_MODO_BINANCE, BINANCE_PAPER) == BINANCE_LIVE


def paper_desactivado_explicitamente() -> bool:
    return leer_variable(VARIABLE_PAPER, TEXTO_VERDADERO) == TEXTO_FALSO


def trading_live_habilitado() -> bool:
    return leer_variable(VARIABLE_TRADING_LIVE, TEXTO_FALSO) == TEXTO_VERDADERO


def avisar_paper_forzado_por_falta_de_paper_false() -> None:
    logger.warning(
        "⚠️ BINANCE_MODE=live detectado pero PAPER_MODE no es 'false' explícito. "
        "Forzando paper mode por seguridad. Para operar en live, debes establecer "
        "PAPER_MODE=false de forma explícita y consciente."
    )


async def esperar_confirmacion_live() -> None:
    capital = os.getenv(VARIABLE_CAPITAL_INICIAL, CAPITAL_DESCONOCIDO)
    logger.critical("🚨 MODO LIVE CON DINERO REAL DETECTADO 🚨")
    logger.critical(f"   Capital en riesgo: {capital} USDT")
    logger.critical(f"   Tienes {SEGUNDOS_CANCELAR_LIVE} segundos para cancelar (Ctrl+C)...")
    await asyncio.sleep(SEGUNDOS_CANCELAR_LIVE)
    logger.critical("🚨 ARRANCANDO EN MODO LIVE — SIN VUELTA ATRÁS")


async def aplicar_politica_modo_live() -> None:
    """Debe ejecutarse antes de leer el modo y de cualquier limpieza."""
    if not binance_en_live():
        return
    if not paper_desactivado_explicitamente():
        avisar_paper_forzado_por_falta_de_paper_false()
        forzar_modo_paper()
    elif not trading_live_habilitado():
        logger.critical("Trading real bloqueado: falta HRM_ENABLE_LIVE_TRADING=true. Se fuerza paper.")
        forzar_modo_paper()
    else:
        await esperar_confirmacion_live()


def determinar_modo_operacion() -> str:
    if paper_desactivado_explicitamente():
        logger.info("🔴 MODO LIVE detectado (PAPER_MODE=false)")
        return MODO_REAL
    logger.info("🟡 MODO SIMULADO detectado (PAPER_MODE!=false)")
    return MODO_SIMULADO
