"""Secuencia completa de arranque: del coordinador al runtime listo para operar."""
from typing import Any, Optional

from api.servicios.servicio_mercado import servicio_mercado
from core.logging import logger
from core.state_manager import enforce_fundamental_rule
from storage.perfil_datos import obtener_ruta_cartera

from orquestacion.auto_aprendizaje import integrar_auto_aprendizaje
from orquestacion.despliegue_inicial import desplegar_posiciones_iniciales
from orquestacion.ensamblado import ensamblar_runtime
from orquestacion.gestor_mercado import asegurar_datos_mercado, cargar_datos_iniciales
from orquestacion.modelos import Runtime


def aplicar_regla_fundamental() -> None:
    logger.info("🛡️ Applying FUNDAMENTAL RULE for simulated mode...")
    try:
        enforce_fundamental_rule()
        logger.info("✅ FUNDAMENTAL RULE applied successfully")
    except Exception as error:
        logger.error(f"❌ FUNDAMENTAL RULE failed: {error}")


def guardar_estado_inicial_cartera(cartera: Any) -> Any:
    logger.info("💾 Serializing initial portfolio state...")
    snapshot = cartera.get_portfolio_state()
    logger.info(f"📸 Initial portfolio snapshot: {snapshot}")
    cartera.save_to_json()
    logger.info("✅ Initial portfolio state saved to {}", obtener_ruta_cartera(modo=cartera.mode))
    return snapshot


async def verificar_mercado_listo(runtime: Runtime) -> bool:
    datos = await asegurar_datos_mercado(runtime.gestor_mercado)
    if datos is None:
        return False
    runtime.estado["market_data"] = datos
    await servicio_mercado.notificar_datos(datos)
    logger.info(f"✅ Market data verificado: {len(datos)} símbolos")
    return True


async def cargar_mercado_inicial(runtime: Runtime) -> Any:
    datos = await cargar_datos_iniciales(runtime.gestor_mercado)
    if datos:
        runtime.estado["market_data"] = datos
    return datos


async def preparar_runtime(coordinador: Any, modo: str) -> Optional[Runtime]:
    """Devuelve el runtime listo para el bucle, o None si no hay datos de mercado."""
    runtime = await ensamblar_runtime(coordinador, modo)
    datos_iniciales = await cargar_mercado_inicial(runtime)
    await desplegar_posiciones_iniciales(runtime, datos_iniciales)
    await integrar_auto_aprendizaje(runtime)
    aplicar_regla_fundamental()
    if not await verificar_mercado_listo(runtime):
        return None
    runtime.snapshot_inicial = guardar_estado_inicial_cartera(runtime.cartera)
    return runtime
