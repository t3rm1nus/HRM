"""Inyección de la cartera en el gestor de órdenes, con varios métodos de respaldo."""
from dataclasses import dataclass
from typing import Any, Callable, Tuple

from core.logging import logger


def inyectar_con_metodo_set(gestor: Any, cartera: Any) -> bool:
    if not hasattr(gestor, 'set_portfolio_manager'):
        return False
    gestor.set_portfolio_manager(cartera)
    return True


def inyectar_como_atributo(gestor: Any, cartera: Any) -> bool:
    gestor.portfolio_manager = cartera
    return True


def inyectar_en_ciclo_de_trading(gestor: Any, cartera: Any) -> bool:
    if not (hasattr(gestor, 'trading_cycle') and hasattr(gestor.trading_cycle, 'position_manager')):
        return False
    gestor.trading_cycle.position_manager.portfolio = cartera
    return True


def inyectar_como_atributo_privado(gestor: Any, cartera: Any) -> bool:
    if not hasattr(gestor, '_portfolio_manager'):
        return False
    gestor._portfolio_manager = cartera
    return True


@dataclass(frozen=True)
class MetodoInyeccion:
    nombre: str
    descripcion: str
    aplicar: Callable[[Any, Any], bool]


METODOS_INYECCION: Tuple[MetodoInyeccion, ...] = (
    MetodoInyeccion("Method 1", "portfolio_manager injected via set_portfolio_manager()", inyectar_con_metodo_set),
    MetodoInyeccion("Method 2", "portfolio_manager injected as direct attribute", inyectar_como_atributo),
    MetodoInyeccion("Method 3", "portfolio_manager injected into trading_cycle.position_manager",
                    inyectar_en_ciclo_de_trading),
    MetodoInyeccion("Method 4", "portfolio_manager injected as _portfolio_manager",
                    inyectar_como_atributo_privado),
)


def intentar_inyeccion(metodo: MetodoInyeccion, gestor: Any, cartera: Any) -> bool:
    try:
        if not metodo.aplicar(gestor, cartera):
            return False
    except Exception as error:
        logger.warning(f"⚠️ {metodo.nombre} failed: {error}")
        return False
    logger.info(f"✅ {metodo.nombre}: {metodo.descripcion}")
    return True


def inyectar_cartera_en_gestor_ordenes(gestor: Any, cartera: Any) -> bool:
    logger.info("🔧 Injecting dependencies...")
    for metodo in METODOS_INYECCION:
        if intentar_inyeccion(metodo, gestor, cartera):
            return True
    logger.error("❌ CRITICAL: Could not inject portfolio_manager into order_manager!")
    logger.error("   OrderManager attributes: " + str(dir(gestor)))
    return False
