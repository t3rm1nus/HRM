"""Estado de arranque y salida de la capa L3."""
from datetime import datetime
from typing import Any, Dict

from comms.config import APAGAR_L3
from core.logging import logger

from orquestacion.constantes import (
    CLAVE_ESTADO_ACTUAL,
    CONFIANZA_L3_INICIAL,
    ESTRATEGIA_L3_DESACTIVADA,
    ESTRATEGIA_L3_ERROR,
    ESTRATEGIA_L3_INICIAL,
    ESTRATEGIA_L3_RESPALDO,
    REGIMEN_L3_DESACTIVADO,
    REGIMEN_L3_ERROR,
    REGIMEN_L3_NEUTRAL,
    SENAL_L3_MANTENER,
)


def crear_salida_l3(regimen: str, tipo_estrategia: str, confianza: float = 0.0) -> Dict[str, Any]:
    return {
        'regime': regimen,
        'signal': SENAL_L3_MANTENER,
        'confidence': confianza,
        'strategy_type': tipo_estrategia,
        'timestamp': datetime.utcnow().isoformat(),
    }


def obtener_estado_inicial(coordinador: Any) -> Dict[str, Any]:
    logger.info("🔧 Getting initial state...")
    try:
        estado = coordinador.get_state(CLAVE_ESTADO_ACTUAL)
        logger.info("✅ Initial state obtained")
        return estado
    except Exception as error:
        logger.error(f"❌ Failed to get state: {error}")
        logger.warning("⚠️ Using fallback state")
        return {
            "market_data": {},
            "total_value": 0.0,
            "l3_output": crear_salida_l3(REGIMEN_L3_ERROR, ESTRATEGIA_L3_RESPALDO),
        }


def asignar_salida_l3(estado: Dict[str, Any], componentes: Dict[str, Any]) -> None:
    if APAGAR_L3:
        estado["l3_output"] = crear_salida_l3(REGIMEN_L3_DESACTIVADO, ESTRATEGIA_L3_DESACTIVADA)
    elif "l3_output" not in estado:
        salida_error = crear_salida_l3(REGIMEN_L3_ERROR, ESTRATEGIA_L3_ERROR)
        estado["l3_output"] = componentes.get('l3_output', salida_error)


def asegurar_salida_l3_no_vacia(estado: Dict[str, Any]) -> None:
    if estado.get("l3_output"):
        return
    estado["l3_output"] = crear_salida_l3(
        REGIMEN_L3_NEUTRAL, ESTRATEGIA_L3_INICIAL, CONFIANZA_L3_INICIAL
    )
    logger.warning("🔄 Fixed empty l3_output in state")


def crear_estado_inicial(coordinador: Any, componentes: Dict[str, Any]) -> Dict[str, Any]:
    estado = obtener_estado_inicial(coordinador)
    asignar_salida_l3(estado, componentes)
    asegurar_salida_l3_no_vacia(estado)
    return estado
