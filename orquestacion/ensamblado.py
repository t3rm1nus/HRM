"""Ensamblado ordenado de todos los componentes del runtime."""
from typing import Any, Dict

from core.logging import logger
from system.shutdown_manager import register_component_for_shutdown

from orquestacion.componentes_base import (
    ejecutar_bootstrap_sistema,
    obtener_cartera,
    obtener_gestor_ordenes,
    obtener_procesador_l2,
)
from orquestacion.estado_inicial import crear_estado_inicial
from orquestacion.gestor_mercado import crear_gestor_mercado
from orquestacion.inyeccion_cartera import inyectar_cartera_en_gestor_ordenes
from orquestacion.modelos import ContextoArranque, NucleoOperativo, Runtime
from orquestacion.orderflow import crear_generador_orderflow, iniciar_captura_orderflow
from orquestacion.pipeline import (
    crear_gestores_posicion,
    crear_pipeline_trading,
    crear_recuperacion_errores,
)
from orquestacion.sincronizacion import sincronizar_cartera_inicial


async def ensamblar_nucleo(componentes: Dict[str, Any], contexto: ContextoArranque) -> NucleoOperativo:
    logger.info("🔧 Verifying critical components...")
    cartera = await obtener_cartera(componentes, contexto)
    gestor_ordenes, cliente_simulado = obtener_gestor_ordenes(componentes, contexto, cartera)
    await sincronizar_cartera_inicial(cartera, cliente_simulado)
    register_component_for_shutdown('portfolio_manager', cartera)
    register_component_for_shutdown('order_manager', gestor_ordenes)
    procesador_l2 = obtener_procesador_l2(componentes)
    inyectar_cartera_en_gestor_ordenes(gestor_ordenes, cartera)
    return NucleoOperativo(cartera, gestor_ordenes, cliente_simulado, procesador_l2)


async def ensamblar_runtime(coordinador: Any, modo: str) -> Runtime:
    componentes = ejecutar_bootstrap_sistema()
    gestor_mercado = crear_gestor_mercado()
    generador = crear_generador_orderflow(await iniciar_captura_orderflow())
    contexto = ContextoArranque(coordinador, modo, gestor_mercado)
    nucleo = await ensamblar_nucleo(componentes, contexto)
    estado = crear_estado_inicial(coordinador, componentes)
    gestores = crear_gestores_posicion(nucleo.cartera, modo)
    pipeline = crear_pipeline_trading(contexto, nucleo, gestores)
    return Runtime(
        coordinador=coordinador, modo=modo, gestor_mercado=gestor_mercado,
        generador_orderflow=generador, cartera=nucleo.cartera,
        gestor_ordenes=nucleo.gestor_ordenes, procesador_l2=nucleo.procesador_l2,
        rotador=gestores[0], pipeline=pipeline,
        recuperacion_errores=crear_recuperacion_errores(), estado=estado,
    )
