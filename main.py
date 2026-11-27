# -*- coding: utf-8 -*-
"""Punto de entrada de HRM: runtime de trading y API FastAPI en el mismo proceso."""
import asyncio
import os
import sys
from types import FrameType
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from orquestacion.constantes import (
    HOST_API_DEFECTO,
    NIVEL_LOG_API,
    PUERTO_API,
    SEPARADOR_ARRANQUE,
    VARIABLE_HOST_API,
    VARIABLES_SILENCIO_TENSORFLOW,
)

# Debe fijarse antes de importar cualquier módulo que cargue TensorFlow.
os.environ.update(VARIABLES_SILENCIO_TENSORFLOW)

import uvicorn

from api.app import app  # Expuesto también para `uvicorn main:app`.
from core.logging import logger
from orquestacion.apagado import (
    apagar_runtime,
    guardar_cartera_al_interrumpir,
    registrar_fallo_fatal,
)
from orquestacion.arranque import preparar_runtime
from orquestacion.bucle_principal import ejecutar_bucle_principal
from orquestacion.coordinacion_estado import (
    adquirir_runtime,
    crear_coordinador_estado,
    preparar_perfil_sesion,
)
from orquestacion.modelos import EstadoEjecucion
from orquestacion.seguridad_modo import aplicar_politica_modo_live, determinar_modo_operacion


async def ejecutar_runtime(evento_apagado: asyncio.Event, ejecucion: EstadoEjecucion) -> None:
    logger.info("Se conserva el estado persistente; limpieza manual bajo demanda.")
    logger.info("🚀 Starting HRM system")
    modo = determinar_modo_operacion()
    preparar_perfil_sesion(modo)
    ejecucion.coordinador = crear_coordinador_estado(modo)
    if not adquirir_runtime(ejecucion.coordinador):
        ejecucion.arranque_rechazado = True
        return
    ejecucion.runtime = await preparar_runtime(ejecucion.coordinador, modo)
    if ejecucion.runtime is None:
        logger.info("👋 HRM System shutdown complete (fail fast)")
        return
    await ejecutar_bucle_principal(ejecucion.runtime, evento_apagado)


async def main(shutdown_event: Optional[asyncio.Event] = None) -> None:
    """Ejecuta el sistema HRM con apagado coordinado."""
    evento_apagado = shutdown_event if shutdown_event is not None else asyncio.Event()
    await aplicar_politica_modo_live()
    ejecucion = EstadoEjecucion()
    try:
        await ejecutar_runtime(evento_apagado, ejecucion)
    except KeyboardInterrupt:
        guardar_cartera_al_interrumpir(ejecucion)
    except Exception as error:
        registrar_fallo_fatal(error, ejecucion)
    finally:
        await apagar_runtime(ejecucion)


class ServidorUvicornHRM(uvicorn.Server):
    """Propaga la señal SIGINT/SIGTERM de Uvicorn al runtime HRM."""

    def __init__(self, configuracion: uvicorn.Config, evento_apagado: asyncio.Event) -> None:
        super().__init__(configuracion)
        self.evento_apagado = evento_apagado

    def handle_exit(self, sig: int, frame: Optional[FrameType]) -> None:
        super().handle_exit(sig, frame)
        self.evento_apagado.set()


def crear_configuracion_api() -> uvicorn.Config:
    return uvicorn.Config(
        app=app,
        host=os.getenv(VARIABLE_HOST_API, HOST_API_DEFECTO),
        port=PUERTO_API,
        log_level=NIVEL_LOG_API,
    )


async def ejecutar_runtime_con_api() -> None:
    """Corre la API en segundo plano y garantiza que ambos servicios reciben el apagado."""
    evento_apagado = asyncio.Event()
    servidor = ServidorUvicornHRM(crear_configuracion_api(), evento_apagado)
    tarea_api = asyncio.create_task(servidor.serve())
    try:
        await main(evento_apagado)
    finally:
        evento_apagado.set()
        servidor.should_exit = True
        await tarea_api


def iniciar_aplicacion() -> None:
    logger.info("🚀 Iniciando HRM Trading System con API FastAPI integrada...")
    logger.info(SEPARADOR_ARRANQUE)
    asyncio.run(ejecutar_runtime_con_api())


if __name__ == "__main__":
    iniciar_aplicacion()
