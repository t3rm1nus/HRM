"""Regresión: Ctrl+C no debe terminar con KeyboardInterrupt tras el apagado de Uvicorn."""
import asyncio
import signal

import uvicorn

from orquestacion.servidor_uvicorn import ServidorUvicornHRM


async def aplicacion_vacia(scope, receive, send):
    return None


def crear_servidor(evento: asyncio.Event) -> ServidorUvicornHRM:
    return ServidorUvicornHRM(uvicorn.Config(app=aplicacion_vacia), evento)


def test_senal_de_interrupcion_activa_el_evento_de_apagado():
    evento = asyncio.Event()
    servidor = crear_servidor(evento)

    with servidor.capture_signals():
        signal.raise_signal(signal.SIGINT)

    assert evento.is_set()
    assert servidor.should_exit


def test_no_relanza_keyboard_interrupt_al_salir():
    servidor = crear_servidor(asyncio.Event())

    with servidor.capture_signals():
        signal.raise_signal(signal.SIGINT)
